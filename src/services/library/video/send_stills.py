"""The still phase of a send: the kept stills of the selected videos land in the labeling project as photos, and
their boxes become its items (plan 13 section 4.10, card VC7).

The send is one job (``library_send``): the combine's page step copies the photos, then :func:`send_stills` walks the
kept stills of the selected videos in pages. Isolation is by scope. Every read of the library's rows runs in the
library's ``project_tx``; the landing, the ingest, the provenance and the items run bound to the target and in its
``project_tx``, so no row of the send lands in the library. A page:

1. leaves out the videos the library's rules no longer let leave it (``SendSelection.keep``: trash, hide and block
   rules failing closed, the locked folder);
2. lands the stills the target does not hold yet through the front (``land_copy`` checks each file's SHA-256 against
   the hash written with the still, and takes only the kept still of a frame of this library's own video);
3. ingests the landed files as photos with ``detect``, ``pose`` and ``open_vocab`` off (the still's boxes are its items;
   the target's detector would add a second item per object) under the run tag of the send, so the copy of an erased
   video's still is found by the erasure like any combine copy;
4. writes the provenance (kind ``combine``, the video as origin, the still's time) in one idempotent statement. The
   ingest commits each photo in its own transactions, so the statement runs in a ``finally`` over what the target
   holds: a page that fails after some photos were stored still names them, and the erasure of the video finds them.
   The transaction of that statement holds the videos (``FOR KEY SHARE``, as a copied page holds its photos): an
   erasure waits and then finds the row. A video already erased, whose copy walk may have passed before the row was
   there, has its copies erased again by this job. The rules are asked again in that transaction too: the stills of a
   video trashed, hidden or locked meanwhile are withdrawn from the target. The checkpoint keeps the page being landed,
   so a job killed in between does the same when it resumes;
5. with the selection's ``include_items`` on, makes each box an item through the ingest's own ``index_items``: a class by name (the target's registry; the
   opinion is the detector's machine label, never validated), key points, mask outline and track in their fields, crop
   vectors from one engine call per still. A re-send replaces the earlier still items of the origin and touches no
   claim of a person. With ``include_items`` off the stills are bare photos: no item, no class made.

Stills of one page with the same bytes are one photo of the target: the first carries the boxes, the later ones are
counted as repeats (their picture is there; their boxes are not added, a second set on the same photo would double
every object). Between pages the job's lease is checked, the cursor is saved in the checkpoint and the progress is
reported; a resumed job starts after the saved cursor.

A still the front cannot land, a file whose bytes changed, or an ingest that fails is counted as failed and never
skipped silently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from src.clients import photo_path_keys
from src.clients.photo_path import CopyItem, get_photo_path_client
from src.clients.photo_path_errors import PhotoPathError
from src.config.project_context import bind_project
from src.core.logging import get_logger
from src.db.repos.photo_provenance import NewProvenance, insert_provenance, photos_only_of_origins
from src.db.repos.photos import photos_by_sha256
from src.db.repos.rerun_reads import photos_by_image_ids
from src.db.repos.video_still_reads import StillRow, stills_page
from src.db.session import async_session_factory, project_tx
from src.domain import video_keys
from src.domain.ingest_class_sources import DEFAULT_PROPOSAL_CLASS_SOURCE, DETECTOR_CLASS_SOURCE
from src.domain.storage_keys import parse_key
from src.domain.wire_ids import to_uuid, to_wire
from src.schemas.curation.internal_ingest import UploadedPhoto, UploadedRequest
from src.schemas.curation.processing import StageOverride
from src.services.classes.registry import get_class_registry
from src.services.curation.detector_class_map import ensure_detector_classes
from src.services.curation.engine_detect import (
    frame_for_items,
    oriented_size,
    photo_file_for_key,
    reprocess_context,
)
from src.services.curation.ingest_index import index_items
from src.services.curation.ingest_library_settings import project_recipe
from src.services.curation.ingest_objects import VideoStillOrigin
from src.services.curation.ingest_rerun import Replaces
from src.services.curation.item_doc import DetectedItem
from src.services.curation.reprocess_box_models import REPROCESS_SOURCE
from src.services.curation.uploaded_ingest import ingest_uploaded
from src.services.erasure.runner import erase_copies_of, withdraw_photos
from src.services.projects.combine import runs, source_hold
from src.services.projects.combine.execute import check_lease
from src.utils.class_names import normalize_class_name


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from src.config.projects import ProjectRecord
    from src.db.repos.rerun_reads import StoredPhoto
    from src.services.curation.ingest import CurationIngestService
    from src.services.projects.combine.selection import KeepPhotos, SendSelection
    from src.tasks.runtime.context import JobContext

logger = get_logger(__name__)

PAGE: Final = 32
"""Stills per page: one landing call, one ingest call and one provenance statement."""
STAGE: Final = 'video_stills'
"""The progress stage of the still phase."""
INGEST_CLIENT: Final = 'ingest'
"""The job's ingest client (``src/tasks/library_send.py`` registers it): the service the worker ingests with."""
STILL_PHOTO_STAGES: Final = StageOverride(detect=False, pose=False, obb=False, open_vocab=False)
"""What the ingest of a still's photo skips: its boxes are its items, the target's detector would add a second one
per object, and the pose, rotated-box and prompt passes would run again on a picture whose objects are already
boxes."""
POSE_DET_SOURCE: Final = 1
"""``DetectedItem.det_source`` of a pose item: a second source beside the objects' (it names its own box detector)."""


@dataclass
class StillCounts:
    """What the still phase did."""

    stills: int = 0
    """Kept stills now in the target with their boxes as items (new photos and photos it already held)."""
    items: int = 0
    failed: int = 0
    """Stills that could not be landed, ingested or indexed: each is in the log with its reason."""
    left_out: set[int] = field(default_factory=set)
    """Videos a page left out because the library's rules no longer let them leave it."""
    repeats: int = 0
    """Stills whose bytes another still of the same page already carried to the target (logged, not on the wire)."""

    def saved(self, after: tuple[int, float]) -> dict[str, Any]:
        """The state a resume starts from: the cursor and the counts so far."""
        return {
            'after': [after[0], after[1]],
            'stills': self.stills,
            'items': self.items,
            'failed': self.failed,
            'repeats': self.repeats,
            'left_out': sorted(self.left_out),
        }

    @classmethod
    def restored(cls, saved: Mapping[str, Any]) -> StillCounts:
        return cls(
            stills=int(saved['stills']),
            items=int(saved['items']),
            failed=int(saved['failed']),
            left_out={int(k) for k in saved['left_out']},
            repeats=int(saved['repeats']),
        )


@dataclass(frozen=True)
class _Landing:
    """What names a still in the target, as the checkpoint keeps it while its page lands."""

    photo_key: int
    """The video's key in the library."""
    video_image_id: uuid.UUID
    t_s: float
    still_sha256: str

    @classmethod
    def read(cls, saved: Sequence[Any]) -> _Landing:
        key, image_id, t_s, sha256 = saved
        return cls(int(key), to_uuid(image_id), float(t_s), str(sha256))


def _landing(row: StillRow) -> list[Any]:
    return [row.photo_key, to_wire(row.video_image_id), row.t_s, row.still_sha256]


def _still_belongs(row: StillRow, library_key: int) -> bool:
    """The still file is one of this library's own video: the front reads the key as the library's and the row is the
    library's by row-level security, so a key naming anything else is refused here, before the front is asked."""
    try:
        parsed = parse_key(row.still_key)
    except ValueError:
        return False
    return (
        parsed.root == 'store'
        and parsed.parts[:2] == ('projects', str(library_key))
        and parsed.parts[5:6] == ('stills',)
        and video_keys.image_id_of(row.still_key) == row.video_image_id
    )


async def _read_page(
    library: ProjectRecord, send: SendSelection, after: tuple[int, float]
) -> tuple[list[StillRow], list[StillRow], tuple[int, float] | None]:
    """``(the page, the stills of it that may leave, the cursor after it)``, read in the library's transaction."""
    assert library.id is not None  # a registry record has its row
    async with async_session_factory()() as session, project_tx(session, library.id):
        page = await stills_page(session, send.video_keys, after=after, limit=PAGE)
        if not page:
            return [], [], None
        videos = sorted({r.photo_key for r in page})
        allowed = set(videos)
        if send.keep is not None:
            allowed = set(await send.keep(session, library.id, videos))
    cursor = (page[-1].photo_key, page[-1].t_s)
    return page, [r for r in page if r.photo_key in allowed], cursor


async def _held(target: ProjectRecord, shas: Sequence[str]) -> dict[str, tuple[int, str]]:
    """The photos the target holds among ``shas`` (hex): hash to ``(photo key, image id)``."""
    assert target.id is not None
    async with async_session_factory()() as session, project_tx(session, target.id):
        found = await photos_by_sha256(session, target.id, [bytes.fromhex(s) for s in shas])
    return {sha.hex(): found_one for sha, found_one in found.items()}


async def _land_and_ingest(
    ctx: JobContext, target: ProjectRecord, fresh: Sequence[StillRow]
) -> None:
    """Land the stills the target does not hold and ingest them as photos (the stage set of
    :data:`STILL_PHOTO_STAGES`, the send's run tag). A still that cannot be landed or ingested is logged here and
    is counted as failed by the caller, which finds it missing from the target."""
    if not fresh:
        return
    landed = await get_photo_path_client().land_copy(
        _key_of(target), [CopyItem(r.still_key, r.still_sha256) for r in fresh]
    )
    photos: list[UploadedPhoto] = []
    for row, out in zip(fresh, landed, strict=True):
        if isinstance(out, PhotoPathError):
            logger.warning(
                'send_still_not_landed',
                video=to_wire(row.video_image_id),
                t_s=row.t_s,
                kind=out.kind,
            )
            continue
        photos.append(
            UploadedPhoto(
                index=len(photos),
                key=out.landing_key,
                identifier=f'{to_wire(row.video_image_id)}@{row.t_s:09.3f}.jpg',
                extension='jpg',
                size=out.content.size,
                imohash=out.content.imohash,
                sha256=out.content.sha256,
            )
        )
    if not photos:
        return

    async def service() -> CurationIngestService:
        base: CurationIngestService = await (await ctx.client(INGEST_CLIENT)).service()
        base.recipe = await project_recipe(STILL_PHOTO_STAGES)
        return base

    request = UploadedRequest(project_key=_key_of(target), run_id=str(ctx.job_id), photos=photos)
    batch = await ingest_uploaded(request, registry=get_class_registry(), service_factory=service)
    for result in batch.results:
        if result.status == 'failed':
            logger.warning('send_still_not_ingested', error=result.error, kind=result.error_kind)


def _key_of(project: ProjectRecord) -> int:
    assert project.lock_key is not None  # a registry record has its key
    return project.lock_key


async def _write_provenance(
    job_id: uuid.UUID,
    library: ProjectRecord,
    target: ProjectRecord,
    rows: Sequence[tuple[StillRow | _Landing, int]],
    keep: KeepPhotos | None,
) -> tuple[set[int], set[int]]:
    """One idempotent statement: a still already named by a row keeps the row it has (the first time kept). Its
    transaction holds the stills' videos and asks the send's rules again. The keys of those the library still has,
    and of those that may still leave it (every still is named all the same, so the copy walk finds it)."""
    assert library.id is not None
    assert target.id is not None
    provenance = [
        NewProvenance(
            photo_key=photo_key,
            kind='combine',
            combine_job_id=job_id,
            origin_project_slug=library.slug,
            origin_image_id=to_wire(row.video_image_id),
            origin_t_s=row.t_s,
        )
        for row, photo_key in rows
    ]
    videos = sorted({row.photo_key for row, _ in rows})
    async with async_session_factory()() as session, project_tx(session, target.id):
        present = await runs.hold_source_photos(session, library.id, videos)
        allowed = present
        if keep is not None:
            allowed = await runs.hold_source_photos(session, library.id, sorted(present), keep)
        await insert_provenance(session, target.id, provenance)
    return present, allowed


async def _withdraw(
    job_id: uuid.UUID, target: ProjectRecord, barred: Sequence[tuple[StillRow | _Landing, int]]
) -> None:
    """Remove the photos this job wrote for videos the rules now hold back. One that also carries the
    still of another video stays."""
    assert target.id is not None
    async with async_session_factory()() as session, project_tx(session, target.id):
        keys = await photos_only_of_origins(
            session,
            target.id,
            sorted({key for _, key in barred}),
            str(job_id),
            sorted({row.video_image_id for row, _ in barred}),
        )
    if keys:
        await withdraw_photos(job_id, target.id, keys)


async def _name_held(
    job_id: uuid.UUID,
    library: ProjectRecord,
    target: ProjectRecord,
    rows: Sequence[StillRow | _Landing],
    keep: KeepPhotos | None,
) -> tuple[dict[str, tuple[int, str]], set[int]]:
    """Write the provenance of every still of ``rows`` the target holds, remove what the ingest kept for one with no
    row, erase the copies of the videos an erasure took meanwhile and withdraw the stills of videos the rules now
    hold back. The hashes the target keeps, and the keys of the videos whose stills leave."""
    now = await _held(target, [r.still_sha256 for r in rows])
    missing = [r.still_sha256 for r in rows if r.still_sha256 not in now]
    named = [(r, now[r.still_sha256][0]) for r in rows if r.still_sha256 in now]
    if not named:
        await source_hold.settle_stills(target, missing)
        return now, set()
    present, allowed = await _write_provenance(job_id, library, target, named, keep)
    gone = [r for r, _ in named if r.photo_key not in present]
    barred = [(r, key) for r, key in named if r.photo_key in present and r.photo_key not in allowed]
    if gone:
        assert library.id is not None
        await erase_copies_of(job_id, library.id, sorted({r.video_image_id for r in gone}))
    if barred:
        await _withdraw(job_id, target, barred)
    if missing:  # last: a store that is down must not keep what was stored from being named
        await source_hold.settle_stills(target, missing)
    left = [*gone, *(r for r, _ in barred)]
    dropped = {r.still_sha256 for r in left} - {
        r.still_sha256 for r, _ in named if r.photo_key in allowed
    }
    return {sha: v for sha, v in now.items() if sha not in dropped}, {r.photo_key for r in left}


def _origin(row: StillRow) -> VideoStillOrigin:
    return VideoStillOrigin(
        {(b.analyser_name, b.analyser_version or None): b.analyser_id for b in row.boxes}
    )


def _points(flat: Sequence[float]) -> list[list[float]]:
    return [[flat[i], flat[i + 1]] for i in range(0, len(flat), 2)]


def _items(
    row: StillRow, classes: Mapping[str, tuple[int, str]], width: int, height: int
) -> list[DetectedItem]:
    """One item per box of the still: the class by name as the target's registry has it, the finder as its box
    origin, the key points, mask outline and track in the fields the detection row writes. A box whose box another
    box of the still repeats exactly (the same finder, the same class) makes one item, as the ingest's own id would."""
    items: list[DetectedItem] = []
    seen: set[tuple[int, str, tuple[float, ...]]] = set()
    for b in row.boxes:
        marker = (b.analyser_id, b.class_name, b.box)
        if marker in seen:
            continue
        seen.add(marker)
        slug = normalize_class_name(b.class_name)
        # a label whose class the target retired is kept as the proposal's name, with no class
        class_id, class_name = classes.get(slug, (None, None))
        x1, y1, x2, y2 = b.box
        extra: dict[str, Any] = {}
        if b.keypoints is not None:
            extra['keypoints'] = list(b.keypoints)
        if b.mask_polygon is not None:
            extra['mask_polygon'] = _points(b.mask_polygon)
        if b.track_no is not None:
            extra['track_no'] = b.track_no
        items.append(
            DetectedItem(
                bbox_pixel=(x1 * width, y1 * height, x2 * width, y2 * height),
                score=b.score,
                class_id=class_id,
                class_name=class_name,
                class_source=DETECTOR_CLASS_SOURCE if class_name else DEFAULT_PROPOSAL_CLASS_SOURCE,
                proposal_name=None if class_name else b.class_name,
                detector_class_name=slug,
                detector_class_id=class_id,
                detector_confidence=b.score,
                box_detector=b.analyser_name,
                box_detector_version=b.analyser_version or None,
                class_detector=b.analyser_name,
                det_source=POSE_DET_SOURCE if b.source == 'pose' else 0,
                extra_fields=extra,
            )
        )
    return items


async def _index_still(
    service: CurationIngestService,
    row: StillRow,
    photo: StoredPhoto,
    classes: Mapping[str, tuple[int, str]],
) -> int:
    """The items of one landed still; how many. The engine reads the stored photo by its key (one call for every
    crop), the ingest embeds, scores and stores the items, a re-send replaces the earlier ones of this origin."""
    file = await photo_file_for_key(photo.storage_key, dimensions=True)
    if file is None:
        raise ValueError(f'the stored still is not readable: {photo.storage_key!r}')
    width, height = oriented_size(file)
    items = _items(row, classes, width, height)
    ctx = await reprocess_context(
        service,
        photo.image_id,
        photo_path_keys.kept_location(photo.storage_key),
        file,
        REPROCESS_SOURCE,
        width=width,
        height=height,
    )
    ctx.gpu_frame = await frame_for_items(
        service, file, items, width=width, height=height, image_id=photo.image_id, whole_frame=False
    )
    origin = _origin(row)
    outcome = await index_items(
        service,
        ctx,
        items,
        video_still=origin,
        replaces=Replaces(video_still=tuple(sorted(origin.analysers.values()))),
    )
    if outcome.result.status != 'success':
        raise RuntimeError(outcome.result.error or 'index_items failed')
    return len(outcome.crop_ids)


def _once_per_content(rows: Sequence[StillRow]) -> tuple[list[StillRow], list[StillRow]]:
    """``(the first still of each content, the later stills of a content already in the list)``, in order."""
    first: dict[str, StillRow] = {}
    repeats: list[StillRow] = []
    for row in rows:
        if row.still_sha256 in first:
            repeats.append(row)
        else:
            first[row.still_sha256] = row
    return list(first.values()), repeats


async def settle_landing(
    job_id: uuid.UUID,
    library: ProjectRecord,
    target: ProjectRecord,
    saved: Sequence[Sequence[Any]],
    keep: KeepPhotos | None,
) -> set[int]:
    """The page a job that stopped was landing (its checkpoint's rows), settled as :func:`_name_held` does. The
    keys of the videos whose stills left."""
    rows = [_Landing.read(v) for v in saved]
    with bind_project(target):
        _, gone = await _name_held(job_id, library, target, rows, keep)
    return gone


async def _land_and_name(
    ctx: JobContext,
    library: ProjectRecord,
    target: ProjectRecord,
    rows: Sequence[StillRow],
    keep: KeepPhotos | None,
) -> tuple[dict[str, tuple[int, str]], set[int]]:
    """Land and ingest what the target does not hold, then name what it holds (:func:`_name_held`, whose answer
    this returns). The naming runs whatever happens to the ingest (``finally``): the ingest commits photo by photo,
    and a photo with no row naming its video would outlive the erasure of that video."""
    held = await _held(target, [r.still_sha256 for r in rows])
    try:
        await _land_and_ingest(ctx, target, [r for r in rows if r.still_sha256 not in held])
    finally:
        now, gone = await _name_held(ctx.job_id, library, target, rows, keep)
    return now, gone


async def _copy_page(
    ctx: JobContext,
    library: ProjectRecord,
    target: ProjectRecord,
    send: SendSelection,
    sendable: Sequence[StillRow],
    counts: StillCounts,
) -> None:
    """One page: land and ingest what the target does not hold, write the provenance, make the items (when the
    send takes items). Every still of the page ends as copied, a repeat or counted failed; the stills of a video
    erased or held back meanwhile leave with it."""
    assert target.id is not None
    owned = [r for r in sendable if _still_belongs(r, _key_of(library))]
    counts.failed += len(sendable) - len(owned)
    unique, repeats = _once_per_content(owned)
    now, gone = await _land_and_name(ctx, library, target, unique, send.keep)
    counts.left_out |= gone
    unique = [r for r in unique if r.photo_key not in gone]
    placed = [(r, now[r.still_sha256]) for r in unique if r.still_sha256 in now]
    counts.failed += len(unique) - len(placed)
    for repeat in repeats:
        if repeat.photo_key in gone:
            continue
        if repeat.still_sha256 in now:
            counts.repeats += 1
            logger.info(
                'send_still_repeats_content',
                video=to_wire(repeat.video_image_id),
                t_s=repeat.t_s,
            )
        else:
            counts.failed += 1
    if not send.include_items:
        counts.stills += len(placed)
        return
    if not placed:
        return
    async with async_session_factory()() as session, project_tx(session, target.id):
        stored = await photos_by_image_ids(session, target.id, sorted({f[1] for _, f in placed}))
    classes = await ensure_detector_classes(
        sorted(
            {(normalize_class_name(b.class_name), b.class_name) for r, _ in placed for b in r.boxes}
        )
    )
    service = await (await ctx.client(INGEST_CLIENT)).service()
    for row, (_key, image_id) in placed:
        try:
            photo = stored.get(image_id)
            if photo is None:
                raise ValueError('the landed still is not stored')
            counts.items += await _index_still(service, row, photo, classes)
            counts.stills += 1
        except (ValueError, RuntimeError) as exc:
            logger.warning(
                'send_still_not_indexed',
                video=to_wire(row.video_image_id),
                t_s=row.t_s,
                error=str(exc),
            )
            counts.failed += 1


async def send_stills(
    ctx: JobContext,
    *,
    library: ProjectRecord,
    target: ProjectRecord,
    send: SendSelection,
    carry: Mapping[str, Any] | None = None,
) -> StillCounts:
    """The still phase over the kept stills of ``send.video_keys``, a page at a time; the counts.

    ``carry`` is the part of the job's checkpoint that is not this phase's (the combine's report): it is written
    back with every cursor, so a resume has both. A resume starts after the cursor ``ctx.resume_from`` holds.

    Raises:
        LeaseLostError: the job lost its lease (nothing more is written).
    """
    if not send.video_keys:
        return StillCounts()
    saved = (ctx.resume_from or {}).get('stills') if isinstance(ctx.resume_from, dict) else None
    counts = StillCounts() if saved is None else StillCounts.restored(saved)
    after = (0, -1.0) if saved is None else (int(saved['after'][0]), float(saved['after'][1]))
    if saved is not None and (killed := saved.get('landing')):  # the page a killed job was landing
        check_lease(ctx)
        counts.left_out |= await settle_landing(ctx.job_id, library, target, killed, send.keep)
    await ctx.checkpoint({**(carry or {}), 'stills': counts.saved(after)})
    while True:
        check_lease(ctx)
        if ctx.cancelled():
            break
        page, sendable, cursor = await _read_page(library, send, after)
        if cursor is None:
            break
        counts.left_out |= {r.photo_key for r in page} - {r.photo_key for r in sendable}
        landing, _ = _once_per_content([r for r in sendable if _still_belongs(r, _key_of(library))])
        state = {**counts.saved(after), 'landing': [_landing(r) for r in landing]}
        await ctx.checkpoint({**(carry or {}), 'stills': state})
        check_lease(ctx)  # nothing is landed that the job's row does not name
        with bind_project(target):
            await _copy_page(ctx, library, target, send, sendable, counts)
        after = cursor
        await ctx.checkpoint({**(carry or {}), 'stills': counts.saved(after)})
        await ctx.progress(
            counts.stills + counts.failed,
            None,
            STAGE,
            {'stills': counts.stills, 'items': counts.items, 'failed': counts.failed},
        )
    return counts


__all__ = ['INGEST_CLIENT', 'PAGE', 'StillCounts', 'send_stills']
