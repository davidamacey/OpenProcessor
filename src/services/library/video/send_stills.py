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
4. writes the provenance (kind ``combine``, the video as origin, the still's time) in one idempotent statement;
5. makes each box an item through the ingest's own ``index_items``: a class by name (the target's registry; the
   opinion is the detector's machine label, never validated), key points, mask outline and track in their fields, crop
   vectors from one engine call per still. A re-send replaces the earlier still items of the origin and touches no
   claim of a person.

A still the front cannot land (a bucket store reads stills from a local store only), a file whose bytes changed, or an
ingest that fails is counted as failed and never skipped silently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from src.clients import photo_path_keys
from src.clients.photo_path import CopyItem, get_photo_path_client
from src.clients.photo_path_errors import PhotoPathError
from src.config.project_context import bind_project
from src.core.logging import get_logger
from src.db.repos.photo_provenance import NewProvenance, insert_provenance
from src.db.repos.photos import photos_by_sha256
from src.db.repos.rerun_reads import photos_by_image_ids
from src.db.repos.video_still_reads import StillRow, stills_page
from src.db.session import async_session_factory, project_tx
from src.domain import video_keys
from src.domain.ingest_class_sources import DETECTOR_CLASS_SOURCE
from src.domain.storage_keys import parse_key
from src.domain.wire_ids import to_wire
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
from src.services.curation.reprocess_pose import REPROCESS_SOURCE
from src.services.curation.uploaded_ingest import ingest_uploaded
from src.utils.class_names import normalize_class_name


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.config.projects import ProjectRecord
    from src.db.repos.rerun_reads import StoredPhoto
    from src.services.curation.ingest import CurationIngestService
    from src.services.projects.combine.selection import SendSelection
    from src.tasks.runtime.context import JobContext

logger = get_logger(__name__)

PAGE: Final = 32
"""Stills per page: one landing call, one ingest call and one provenance statement."""
INGEST_CLIENT: Final = 'ingest'
"""The job's ingest client (``src/tasks/library_send.py`` registers it): the service the worker ingests with."""
STILL_PHOTO_STAGES: Final = StageOverride(detect=False, pose=False, open_vocab=False)
"""What the ingest of a still's photo skips: its boxes are its items, the target's detector would add a second one
per object, and the pose and prompt passes would run again on a picture whose people are already boxes."""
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
    ctx: JobContext,
    library: ProjectRecord,
    target: ProjectRecord,
    rows: Sequence[tuple[StillRow, int]],
) -> None:
    """One idempotent statement: a still already named by a row keeps the row it has (the first time kept)."""
    assert target.id is not None
    provenance = [
        NewProvenance(
            photo_key=photo_key,
            kind='combine',
            combine_job_id=ctx.job_id,
            origin_project_slug=library.slug,
            origin_image_id=to_wire(row.video_image_id),
            origin_t_s=row.t_s,
        )
        for row, photo_key in rows
    ]
    async with async_session_factory()() as session, project_tx(session, target.id):
        await insert_provenance(session, target.id, provenance)


def _origin(row: StillRow) -> VideoStillOrigin:
    return VideoStillOrigin(
        {(b.analyser_name, b.analyser_version or None): b.analyser_id for b in row.boxes}
    )


def _points(flat: Sequence[float]) -> list[list[float]]:
    return [[flat[i], flat[i + 1]] for i in range(0, len(flat), 2)]


def _items(
    row: StillRow, classes: dict[str, tuple[int, str]], width: int, height: int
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
        class_id, class_name = classes[slug]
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
                class_source=DETECTOR_CLASS_SOURCE,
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


async def _index_still(service: CurationIngestService, row: StillRow, photo: StoredPhoto) -> int:
    """The items of one landed still; how many. The engine reads the stored photo by its key (one call for every
    crop), the ingest embeds, scores and stores the items, a re-send replaces the earlier ones of this origin."""
    file = await photo_file_for_key(photo.storage_key, dimensions=True)
    if file is None:
        raise ValueError(f'the stored still is not readable: {photo.storage_key!r}')
    width, height = oriented_size(file)
    classes = await ensure_detector_classes(
        sorted({(normalize_class_name(b.class_name), b.class_name) for b in row.boxes})
    )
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


async def _copy_page(
    ctx: JobContext,
    library: ProjectRecord,
    target: ProjectRecord,
    sendable: Sequence[StillRow],
    counts: StillCounts,
) -> None:
    """One page: land and ingest what the target does not hold, write the provenance, make the items. Every still
    of the page ends as copied or counted failed."""
    assert target.id is not None
    owned = [r for r in sendable if _still_belongs(r, _key_of(library))]
    held = await _held(target, [r.still_sha256 for r in owned])
    await _land_and_ingest(ctx, target, [r for r in owned if r.still_sha256 not in held])
    now = await _held(target, [r.still_sha256 for r in owned])
    placed = [(r, now[r.still_sha256]) for r in owned if r.still_sha256 in now]
    counts.failed += len(sendable) - len(placed)
    if not placed:
        return
    await _write_provenance(ctx, library, target, [(r, found[0]) for r, found in placed])
    async with async_session_factory()() as session, project_tx(session, target.id):
        stored = await photos_by_image_ids(session, target.id, sorted({f[1] for _, f in placed}))
    service = await (await ctx.client(INGEST_CLIENT)).service()
    for row, (_key, image_id) in placed:
        try:
            photo = stored.get(image_id)
            if photo is None:
                raise ValueError('the landed still is not stored')
            counts.items += await _index_still(service, row, photo)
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
    ctx: JobContext, *, library: ProjectRecord, target: ProjectRecord, send: SendSelection
) -> StillCounts:
    """The still phase over the kept stills of ``send.video_keys``, a page at a time; the counts."""
    counts = StillCounts()
    if not send.video_keys:
        return counts
    after = (0, -1.0)
    while True:
        if ctx.cancelled():
            break
        page, sendable, cursor = await _read_page(library, send, after)
        if cursor is None:
            break
        counts.left_out |= {r.photo_key for r in page} - {r.photo_key for r in sendable}
        with bind_project(target):
            await _copy_page(ctx, library, target, sendable, counts)
        after = cursor
    return counts


__all__ = ['INGEST_CLIENT', 'PAGE', 'StillCounts', 'send_stills']
