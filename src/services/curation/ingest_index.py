"""The index half of ingest: everything after a detector (or a dataset) has produced items for one
decoded image, up to the record.

:class:`~src.services.curation.ingest.CurationIngestService` splits one image's ingest into
``ingest_image`` (decode, dedup, image identity) and :func:`index_items` (this module): per-crop
and whole-frame PE vectors, blur quality, the object ids, then :func:`commit_group`, which stores a
group of photos in ONE transaction of the bound project or none of it (15a section 7):

1. the analysers the rows name (each detector of a box-origin pair, the open-vocabulary run that
   found a photo's objects, the renditions table, the capture reader), before any lock; an object
   of any other origin fails its photo;
2. the ``imohash`` locks of the new photos (rank 3), sorted, then the locks of the folder keys they write (same rank,
   after the ``imohash`` locks in every transaction): one present photo per folder key is kept by ingest, so a
   new photo whose key a photo holds now fails ``changed_meanwhile`` and its retry resolves it as a refresh;
3. a stored photo with the same SHA-256 answers ``duplicate``; an id another photo took meanwhile
   (an ``imohash`` collision stored first) fails that photo, a retry resolves it;
4. the original-hash locks (``LIBRARY_ORIGINAL_HASH``) of the photos it inserts, then the photo rows.
   The original was kept in the store before this transaction (the upload's ``keep``, combine's
   ``place_files``), so an erase of the same bytes may have forgotten it in between: under the lock
   each kept original is looked up in the store, and a photo whose original is gone is not stored
   (it fails, a new upload keeps it again), so no row ever names a removed original; a library's
   new photos get their two face ledger rows ``pending`` beside them (INTERFACE section 7). A folder file edited
   in place (``ctx.refresh``) is not inserted: its photo is locked (rank 5), read again and rewritten with the new
   content by :func:`~src.services.curation.ingest_refresh.refresh_rows`, after its derived rows are deleted, and
   the steps below write it like a new photo (``docs/design/changed_file_same_photo_plan.md`` section 6);
5. :func:`~src.services.record.attach.attach` (the photo locks, rank 5, then the items): the found
   objects become items with their ``detections`` rows, the ``photo_derivatives`` and
   ``photo_capture`` rows, and the fold;
6. the vectors of the new items and photos in the project's primary spaces (a subject without one
   gets its gap), the analysis ledger, the near-duplicate pending marks and one ``crop.created``
   event per new item; the wake-up follows the commit.

A photo's own refusal (a duplicate, a taken id, an object with no box origin) is a value; a
database failure of the whole group runs the group again photo by photo, so one photo cannot fail
the others. A pool timeout and a lost connection raise (the request answers 503).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from sqlalchemy.exc import OperationalError, SQLAlchemyError, TimeoutError as PoolTimeoutError

from src.clients.photo_path import get_photo_path_client
from src.clients.photo_path_errors import PhotoPathCallError, PhotoPathError
from src.config.project_context import current_project_key
from src.core.logging import get_logger
from src.db.repos.analysers import LedgerEntry, clear_stage_off, record_ledger, renditions_analyser
from src.db.repos.library_files import stored_at_keys
from src.db.repos.photos import (
    NewPhoto,
    PhotoIdentity,
    insert_photos,
    lock_imohashes,
    lock_original_hashes,
    lock_storage_keys,
    photo_keys_by_image_id,
    photos_by_sha256,
)
from src.db.session import async_session_factory, project_tx
from src.domain.account_words import ACCOUNT_REFUSALS
from src.domain.embedding_state import EMBEDDED, FAILED
from src.domain.staged_analysis import STAGE_OFF_REASON
from src.domain.storage_keys import STORE_ROOT, is_quarantinable, original_sha
from src.services.accounts import quota
from src.services.config_store.bound_project import bound_project_id
from src.services.curation.ingest_detector_items import detector_identity
from src.services.curation.ingest_group_rows import (
    classify_ledger,
    face_rule,
    grown_photos,
    held_items,
    kept_items,
    library_photos,
    new_items,
    photo_rows,
    pose_ledger,
    replaced_photos,
    text_written,
)
from src.services.curation.ingest_library import (
    encoder_targets,
    is_library,
    pending_face_work,
    store_library,
)
from src.services.curation.ingest_models import (
    ERROR_KIND_BLUR,
    ERROR_KIND_BULK_INDEX,
    ERROR_KIND_CHANGED_MEANWHILE,
    ERROR_KIND_DETECTOR_INFER,
    ERROR_KIND_QUOTA_EXCEEDED,
    DetectorError,
    IngestResult,
)
from src.services.curation.ingest_objects import (
    IMPORT_ANALYSER_NAME,
    Detectors,
    ImportOrigin,
    OpenVocabOrigin,
    Suggestions,
    VideoStillOrigin,
    classify_analysers,
    detector_analysers,
    found_objects,
    import_analysers,
    main_detector_analyser,
    open_vocab_analysers,
    origin_analyser,
    profile_settings,
)
from src.services.curation.ingest_policy import registry_name_index, select_for_embedding
from src.services.curation.ingest_refresh import (
    FaceRefresh,
    Refresh,
    forget_old_faces,
    forget_old_raw_previews,
    refresh_of,
    refresh_rows,
    stale_raw_previews,
)
from src.services.curation.ingest_region_seed import seed_region_stage
from src.services.curation.ingest_rerun import Replaces, delete_replaced
from src.services.curation.ingest_vectors import (
    place_created,
    revisions_before,
    write_spaces,
    write_vectors,
)
from src.services.curation.ingest_workspace_faces import store_workspace_faces
from src.services.curation.item_doc import DetectedItem, detector_crop_id
from src.services.curation.ops_metrics import count_batch_fallback
from src.services.detection.geometry import bbox_norm as _bbox_norm_fn
from src.services.embedding_spaces.encoder_guard import require_encoder_for
from src.services.events.publish import apublish_crops_created
from src.services.library.changes import announce_library_changed
from src.services.library.metadata.sidecar_import import import_after_commit, pending_marks
from src.services.near_duplicates.content_key import IMOHASH_COLLISIONS, content_image_id
from src.services.near_duplicates.pending import enqueue_pending
from src.services.record.attach import attach
from src.services.record.context import fold_context
from src.services.record.person_capture import keep_person_set
from src.services.source_backfill.capture import capture_analyser
from src.utils.retry import MODEL_CALL_ERRORS
from src.utils.stage_timing import stage_timer


# What the Laplacian-variance maths raises: a missing engine frame, a degenerate frame.
BLUR_ERRORS = (ValueError, ArithmeticError)

#: Failures of the whole connection, not of a photo: the 503 handlers answer them.
_DATABASE_DOWN = (PoolTimeoutError, OperationalError)


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.library_files import StoredAtKey
    from src.db.repos.photo_refresh import PhotoFace
    from src.domain.capture_metadata import CaptureMetadata
    from src.domain.content_ref import ContentRef
    from src.services.curation.ingest import CurationIngestService
    from src.services.curation.ingest_classify_items import ClassifyOrigin
    from src.services.curation.ingest_gpu_decode import GpuDecodeFrame
    from src.services.curation.ingest_pose_items import PoseOrigin
    from src.services.record.attach import AttachOutcome


logger = get_logger(__name__)


@dataclass
class ImageContext:
    """One image the engine decoded, ready for :func:`index_items`.

    ``created`` is False when the content lookup resolved the file to a photo the project already
    stores: its objects are attached to that photo and no photo row is written. A refresh (``refresh`` set) is
    ``created`` too: the photo at the file's key takes the new content, and everything the pixels make is written
    again like a new photo's (``docs/design/changed_file_same_photo_plan.md`` section 6).
    """

    image_id: str
    image_path: str
    """What the request named (a path, an upload's file name): echoed in the result, never stored."""
    created: bool
    width: int
    height: int
    imohash: str
    content: ContentRef
    source: str
    source_identifier: str | None = None
    ingest_run_id: str | None = None
    client_metadata: dict[str, Any] | None = None
    """What the client sent with the photo (the core library's ``metadata`` and ``image_path``)."""
    gpu_frame: GpuDecodeFrame | None = None
    decode_route: str | None = None
    """Which decode route the pixels took (:mod:`src.domain.decode_route`); stored on a new photo."""
    capture: CaptureMetadata | None = None
    """The file's capture metadata as read, location included (``repr`` hides it); ``None`` for a
    photo the project already stores."""
    refresh: StoredAtKey | None = None
    """The photo at the file's key that this ingest rewrites with the file's new content (it keeps its ``photo_key``
    and ``image_id``); ``None`` for a new photo and for a stored one."""
    source_version: str | None = None
    """``<mtime_ns>:<size>`` of the folder file the content was read from, stored on a new or refreshed photo."""

    def require_frame(self) -> GpuDecodeFrame:
        """The engine's frame; raises when none was attached (a context is indexed only after the
        engine answered for it)."""
        if self.gpu_frame is None:
            msg = f'image {self.image_id} has no engine frame to index'
            raise ValueError(msg)
        return self.gpu_frame


@dataclass
class IndexOutcome:
    result: IngestResult
    crop_ids: list[str] = field(default_factory=list)
    """The wire id of each object's item, in the order of the photo's objects."""
    created_ids: list[str] = field(default_factory=list)
    """The items this ingest created."""
    removed: int = 0
    """The items ``attach`` removed from the group's photos (no detection and no live claim left):
    what a re-run of one photo reports."""


async def embed_items(
    service: CurationIngestService,
    items: list[DetectedItem],
    crops: GpuDecodeFrame,
    width: int,
    height: int,
    image_path: str,
) -> None:
    """Give the items the project's embedding policy selects a vector and
    stamp every item's ``embedding_state``: ``embedded``, ``failed`` (the
    encoder raised, or the choice runs no ``embed_crops`` so the engine made no crop vector) or the
    policy's skip state. Only selected crops reach the encoder; a skipped item keeps no vector of
    any kind."""
    states = select_for_embedding(
        items,
        service.policy.embedding,
        width,
        height,
        embed_crops=service.recipe.runs('embed_crops'),
    )
    wanted: list[int] = []
    for i, state in enumerate(states):
        if state == EMBEDDED:
            wanted.append(i)
        else:
            items[i].embedding_state = state
            items[i].pe_embedding = None
    try:
        for i in wanted:
            items[i].pe_embedding = crops.crop_embedding(items[i])
    except MODEL_CALL_ERRORS as exc:
        logger.warning('ingest_embed_crops_failed', path=image_path, error=str(exc))
    for i in wanted:
        items[i].embedding_state = EMBEDDED if items[i].pe_embedding is not None else FAILED


async def _whole_frame_vector(service: CurationIngestService, ctx: ImageContext) -> Any:
    """The image's whole-frame vector, or ``None`` when the choice runs no ``embed_frame`` (the
    engine computed none) or when the encoder fails."""
    if not service.recipe.runs('embed_frame'):
        return None
    try:
        return ctx.require_frame().whole_embedding
    except MODEL_CALL_ERRORS as exc:
        logger.warning('ingest_embed_whole_frame_failed', path=ctx.image_path, error=str(exc))
        return None


@dataclass
class PreparedImage:
    """One image with everything computed before its record is written: vectors, blur, ids."""

    ctx: ImageContext
    items: list[DetectedItem]
    cids: list[str]
    bnorms: list[list[float]]
    full_var: float | None
    box_vars: list[float | None]
    whole_frame_embedding: Any
    detector_errors: list[DetectorError]
    open_vocab: OpenVocabOrigin | None = None
    """The run that found the objects when it is an open-vocabulary run, not a detector."""
    import_origin: ImportOrigin | None = None
    """The import that brought some of the objects (its boxes sit beside the detector's)."""
    replaces: Replaces | None = None
    """What a re-run replaces on this stored photo (``ctx.created`` is False)."""
    pose: PoseOrigin | None = None
    """The pose model that ran on this photo: the box origin of its people among the items, and the ``pose``
    ledger row's ``done`` (``None``: no pose pass ran on this photo in this call)."""
    video_still: VideoStillOrigin | None = None
    """The finders of the boxes of a video's kept still, when this photo is one (a send from a library's video)."""
    box_exposures: list[tuple[float, float] | None] | None = None
    """Per item, the ``(dark, bright)`` shares of its box (``None`` for a box the engine counted no pixel in);
    ``None`` when the photo's frame carried no per-box exposure."""
    classify: ClassifyOrigin | None = None
    """The classifier that answered this photo's boxes (each item holds its own answer): the source of their class
    opinions and the ``classifier`` ledger row's ``done`` (``None``: no classifier ran on this photo in this call)."""


def _result(ctx: ImageContext, status: str, **fields: Any) -> IngestResult:
    return IngestResult(
        status=status,
        image_path=ctx.image_path,
        source_identifier=ctx.source_identifier,
        imohash=ctx.imohash,
        **fields,
    )


def _failed(ctx: ImageContext, message: str, kind: str) -> IndexOutcome:
    return IndexOutcome(result=_result(ctx, 'failed', error=message, error_kind=kind))


def _changed_meanwhile(ctx: ImageContext) -> IndexOutcome:
    """The file changed, or another run stored it, while this one worked: nothing is written and the queue sends it
    again."""
    msg = 'the file changed while it was being read; it will be tried again'
    return _failed(ctx, msg, ERROR_KIND_CHANGED_MEANWHILE)


async def prepare_image(
    service: CurationIngestService,
    ctx: ImageContext,
    items: list[DetectedItem],
    *,
    detector_errors: list[DetectorError] | None = None,
    open_vocab: OpenVocabOrigin | None = None,
    import_origin: ImportOrigin | None = None,
    replaces: Replaces | None = None,
    pose: PoseOrigin | None = None,
    video_still: VideoStillOrigin | None = None,
    classify: ClassifyOrigin | None = None,
) -> PreparedImage | IndexOutcome:
    """Embed, score and name the items of one decoded image; a failed result when the blur
    cannot be computed."""
    frame = ctx.require_frame()
    await embed_items(service, items, frame, ctx.width, ctx.height, ctx.image_path)
    whole_frame_embedding = await _whole_frame_vector(service, ctx) if ctx.created else None
    try:
        full_var = frame.full_var()
    except BLUR_ERRORS as exc:
        logger.error('ingest_blur_failed', path=ctx.image_path, error=str(exc))
        return _failed(ctx, str(exc), ERROR_KIND_BLUR)
    bnorms = [_bbox_norm_fn(it.bbox_pixel, ctx.width, ctx.height) for it in items]
    cids = [detector_crop_id(ctx.image_id, bn, it) for bn, it in zip(bnorms, items, strict=True)]
    box_vars: list[float | None] = [frame.box_var(item) for item in items]
    return PreparedImage(
        ctx, items, cids, bnorms, full_var, box_vars, whole_frame_embedding,
        detector_errors or [], open_vocab, import_origin, replaces, pose, video_still,
        [frame.box_exposure(item) for item in items], classify,
    )  # fmt: skip


def _new_photo(p: PreparedImage) -> NewPhoto | None:
    """The photo row of a new image; ``None`` when the engine's answer lacks the frame or key."""
    ctx, frame = p.ctx, p.ctx.require_frame()
    if frame.frame is None or frame.storage_key is None or ctx.decode_route is None:
        return None
    width, height = frame.photo_size
    return NewPhoto(
        image_id=ctx.image_id,
        imohash=bytes.fromhex(ctx.content.imohash),
        content_sha256=bytes.fromhex(ctx.content.sha256),
        storage_key=frame.storage_key,
        size_bytes=ctx.content.size,
        width=width,
        height=height,
        frame=frame.frame,
        decode_route=ctx.decode_route,
        source=ctx.source,
        source_identifier=ctx.source_identifier,
        ingest_run_tag=ctx.ingest_run_id,
        client_metadata=ctx.client_metadata,
        source_version=ctx.source_version,
    )


@dataclass
class _Group:
    """A group's photos as the transaction decides them: refused ones keep their outcome."""

    prepared: Sequence[PreparedImage]
    outcomes: dict[int, IndexOutcome] = field(default_factory=dict)
    photo_keys: dict[int, int] = field(default_factory=dict)
    """Photo index in the group to its ``photo_key`` (a photo being stored now)."""
    inserted: set[int] = field(default_factory=set)
    """The photos written as new photos this transaction: the inserted ones and the refreshed ones."""
    refreshed: dict[int, Refresh] = field(default_factory=dict)
    """Photo index in the group to the refresh applied to its stored photo (``photo_keys`` holds its key)."""
    faces: dict[int, FaceRefresh] = field(default_factory=dict)
    """Photo index of a refreshed photo to what the face rule decided for its faces."""

    def live(self) -> list[int]:
        return [i for i in range(len(self.prepared)) if i not in self.outcomes]


def _refuse_unknown_origins(
    group: _Group, detectors: Detectors, open_vocab: dict[int, int], imported: dict[int, int]
) -> None:
    for i in group.live():
        p = group.prepared[i]
        if any(
            origin_analyser(p, it, detectors, open_vocab.get(i), imported.get(i)) is None
            for it in p.items
        ):
            group.outcomes[i] = _failed(
                p.ctx,
                'an object names no detector of the project as its box origin',
                ERROR_KIND_DETECTOR_INFER,
            )


@dataclass(frozen=True)
class PhotoStore:
    """What :func:`store_new_photos` decided, by the wire ``image_id`` of each row."""

    stored: dict[str, int]
    """Stored now: image id to ``photo_key``."""
    duplicate: dict[str, str]
    """Not stored, the project holds these exact bytes: image id to the held photo's image id."""
    taken: set[str]
    """Not stored, the id names other bytes already (an imohash collision stored first)."""
    raced: set[str]
    """Not stored, a concurrent transaction stored the id between the read and the insert."""
    lost: set[str]
    """Not stored, the kept original was erased between its ``keep`` and the original's lock."""
    unframed: set[str]
    """The ``unframed`` photos of the call that are neither duplicate nor taken."""
    over_quota: set[str] = field(default_factory=set)
    """Not stored, the owner's quota has no room for the stored original (only when the caller asked)."""
    refreshed: dict[str, int] = field(default_factory=dict)
    """Rewritten now (a ``refreshing`` row): image id to ``photo_key``."""
    faces: dict[int, list[PhotoFace]] = field(default_factory=dict)
    """The still-photo faces each rewritten photo had before, by ``photo_key``."""
    face_vectors: dict[int, Sequence[float]] = field(default_factory=dict)
    """The embeddings of the old machine faces of the photos that were cropped or turned, by face key."""
    changed: set[str] = field(default_factory=set)
    """Not stored, a photo is present at the file's folder key now (only when the caller asked for one present photo per
    folder key): another run stored the file between this run's read and its write, and the retry resolves it as a
    refresh."""


async def _originals_gone(lock_key: int, rows: Sequence[NewPhoto]) -> set[str]:
    """The image ids of the rows naming a kept original of the project that is no longer in the
    store. Called under the originals' locks: an erase that forgot one has committed, and none can
    forget one until this transaction ends. The front looks the originals up in its store, a local
    folder or an object store alike; a lookup it cannot answer raises, so a kept original that
    cannot be looked up is not recorded."""
    kept = {r.image_id: r.storage_key for r in rows if original_sha(r.storage_key, lock_key)}
    if not kept:
        return set()
    answers = await get_photo_path_client().originals_present(lock_key, list(kept.values()))
    gone: set[str] = set()
    for image_id, answer in zip(kept, answers, strict=True):
        if isinstance(answer, PhotoPathError):
            raise PhotoPathCallError(
                f'cannot look up the kept original {answer.key}: {answer.kind}: {answer.detail}'
            )
        if not answer:
            gone.add(image_id)
    return gone


async def _over_quota(
    session: AsyncSession, project: uuid.UUID, rows: Sequence[NewPhoto]
) -> set[str]:
    """The image ids of the rows the owner's quota has no room for. A folder photo is read in place and
    costs no space: only a row that names a stored original (the rows the counter counts) is asked."""
    counted = [r for r in rows if r.storage_key.startswith(f'{STORE_ROOT}/')]
    if not counted:
        return set()
    admitted = await quota.admit(session, project, [r.size_bytes for r in counted])
    return {r.image_id for r, fits in zip(counted, admitted, strict=True) if not fits}


async def _present_at_key(
    session: AsyncSession, project: uuid.UUID, rows: Sequence[NewPhoto], folder_keys: Sequence[str]
) -> set[str]:
    """The image ids of the rows whose folder key already holds a present photo, or whose key an earlier row of the
    call has: read under the key locks, so what it sees is what the insert then writes beside."""
    present = {
        key
        for key, photos in (await stored_at_keys(session, project, folder_keys)).items()
        if any(p.source_state == 'present' for p in photos)
    }
    changed: set[str] = set()
    taken = set(present)
    for row in rows:
        if not is_quarantinable(row.storage_key):
            continue
        if row.storage_key in taken:
            changed.add(row.image_id)
        taken.add(row.storage_key)
    return changed


async def store_new_photos(
    session: AsyncSession,
    project: uuid.UUID,
    lock_key: int,
    rows: Sequence[NewPhoto],
    unframed: Sequence[PhotoIdentity] = (),
    *,
    owner_quota: bool = False,
    one_per_key: bool = False,
    refreshing: Sequence[Refresh] = (),
) -> PhotoStore:
    """Steps 2 to 4 of the module text: the imohash locks, the SHA-256 duplicate check, the taken-id
    check, the original-hash locks and the insert. A row whose image id an earlier row of the call
    already has is left out of every answer: the caller decides that repeat. An ``unframed``
    photo (the engine gave no row to store) goes through the duplicate and taken checks only, so a
    duplicate or taken one is reported as that before it is refused for its missing frame.

    ``owner_quota`` (the ingest of a batch, not a combine) admits the rows that name a stored original against
    the owner's quota in this transaction, just before the insert, and leaves the rest in ``over_quota``.

    ``one_per_key`` (ingest) keeps one present photo per folder key without a unique index (plan section 8): the
    advisory locks of the rows' folder keys are taken after the imohash locks (the same order in every transaction),
    and under them a row whose key already holds a present photo (stored since the caller's read, or by an earlier row
    of this call) is left out as ``changed``. Combine, which copies a folder key a target may hold, and the
    registration of videos do not ask.

    ``refreshing`` are the photos a folder file edited in place rewrites (:func:`~src.services.curation.ingest_refresh.
    refresh_rows`): they join the imohash locks, the folder-key locks and the SHA-256 check (bytes another photo holds
    are a ``duplicate`` of it), and are rewritten after the inserts, under the photo lock; one that is not what the
    caller resolved is left in ``changed``.

    On a bound library each stored photo gets its ``face_detector`` and ``face_grouping`` ledger
    rows ``pending`` here, in the caller's transaction: this is the one product path that adds a
    photo to a library (``tests/library/test_library_photo_writers.py`` pins its callers). A video
    gets ``face_detector`` only; its ``face_grouping`` row comes when its analysis finishes."""
    every: list[PhotoIdentity] = [*rows, *unframed]
    hashed = [*(r.content.imohash for r in refreshing), *(r.imohash for r in every)]
    await lock_imohashes(session, project, sorted({h.hex() for h in hashed}))
    keys = [*(r.storage_key for r in rows), *(r.storage_key for r in refreshing)]
    folder_keys = sorted({k for k in keys if is_quarantinable(k)})
    if one_per_key or refreshing:
        await lock_storage_keys(session, project, folder_keys)
    held = await photos_by_sha256(
        session,
        project,
        [*(r.content.content_sha256 for r in refreshing), *(r.content_sha256 for r in every)],
    )
    taken_ids = await photo_keys_by_image_id(
        session, project, [r.image_id for r in every if r.content_sha256 not in held]
    )
    duplicate: dict[str, str] = {}
    taken: set[str] = set()
    fresh: list[NewPhoto] = []
    seen: set[str] = set()
    for row in every:
        if row.content_sha256 in held:
            duplicate[row.image_id] = held[row.content_sha256][1]
        elif row.image_id in taken_ids:
            taken.add(row.image_id)
        elif isinstance(row, NewPhoto) and row.image_id not in seen:
            seen.add(row.image_id)
            fresh.append(row)
    changed = await _present_at_key(session, project, fresh, folder_keys) if one_per_key else set()
    fresh = [r for r in fresh if r.image_id not in changed]
    rewrite: list[Refresh] = []
    for refresh in refreshing:
        holder = held.get(refresh.content.content_sha256)
        if holder is not None and holder[1] != refresh.image_id:
            duplicate[refresh.image_id] = holder[1]
        else:
            rewrite.append(refresh)
    await lock_original_hashes(session, lock_key, [r.content_sha256.hex() for r in fresh])
    lost = await _originals_gone(lock_key, fresh)
    fresh = [r for r in fresh if r.image_id not in lost]
    over_quota = await _over_quota(session, project, fresh) if owner_quota else set()
    fresh = [r for r in fresh if r.image_id not in over_quota]
    stored = await insert_photos(session, project, fresh)
    if stored and is_library():
        kinds = {r.image_id: r.media_kind for r in fresh}
        media_kinds = {key: kinds[image_id] for image_id, key in stored.items()}
        await record_ledger(session, project, await pending_face_work(session, media_kinds))
    rewritten = await refresh_rows(session, project, lock_key, rewrite)
    raced = {r.image_id for r in fresh if r.image_id not in stored}
    return PhotoStore(
        stored=stored,
        duplicate=duplicate,
        taken=taken,
        raced=raced,
        lost=lost,
        over_quota=over_quota,
        refreshed=rewritten.refreshed,
        faces=rewritten.faces,
        face_vectors=rewritten.face_vectors,
        changed=changed | rewritten.changed,
        unframed={
            r.image_id for r in unframed if r.image_id not in duplicate and r.image_id not in taken
        },
    )


def _map_refreshed(group: _Group, refreshing: Mapping[int, Refresh], answer: PhotoStore) -> None:
    """Each refreshed photo's answer from :func:`store_new_photos` mapped to its outcome: a duplicate of the photo
    that holds the new bytes, rewritten (the group then writes it like a new photo), or changed meanwhile."""
    for i, refresh in refreshing.items():
        ctx = group.prepared[i].ctx
        if refresh.image_id in answer.duplicate:
            group.outcomes[i] = IndexOutcome(
                result=_result(ctx, 'duplicate', image_id=answer.duplicate[refresh.image_id])
            )
        elif refresh.image_id in answer.refreshed:
            group.photo_keys[i] = answer.refreshed[refresh.image_id]
            group.inserted.add(i)
            group.refreshed[i] = refresh
            plan = face_rule(
                ctx, refresh, answer.faces.get(group.photo_keys[i], []), answer.face_vectors
            )
            if plan is not None:
                group.faces[i] = plan
        else:
            group.outcomes[i] = _changed_meanwhile(ctx)


async def _insert_new(
    session: AsyncSession, project: uuid.UUID, lock_key: int, group: _Group
) -> None:
    """The group's new photos and refreshed photos through :func:`store_new_photos`, each answer mapped to its
    outcome."""
    asked: dict[int, PhotoIdentity] = {}
    refreshing: dict[int, Refresh] = {}
    for i in (i for i in group.live() if group.prepared[i].ctx.created):
        p = group.prepared[i]
        framed = _new_photo(p)
        if p.ctx.refresh is not None:
            if framed is None:
                msg = 'the engine answered no frame, decode route or key for this photo'
                group.outcomes[i] = _failed(p.ctx, msg, ERROR_KIND_BULK_INDEX)
            else:
                refreshing[i] = refresh_of(framed, p.ctx.refresh, text_written=text_written(p.ctx))
            continue
        asked[i] = framed or PhotoIdentity(
            image_id=p.ctx.image_id,
            imohash=bytes.fromhex(p.ctx.content.imohash),
            content_sha256=bytes.fromhex(p.ctx.content.sha256),
        )
    answer = await store_new_photos(
        session,
        project,
        lock_key,
        [r for r in asked.values() if isinstance(r, NewPhoto)],
        [r for r in asked.values() if not isinstance(r, NewPhoto)],
        owner_quota=True,
        one_per_key=True,
        refreshing=list(refreshing.values()),
    )
    _map_refreshed(group, refreshing, answer)
    seen: set[str] = set()
    for i, row in asked.items():
        ctx = group.prepared[i].ctx
        if row.image_id in answer.duplicate:
            group.outcomes[i] = IndexOutcome(
                result=_result(ctx, 'duplicate', image_id=answer.duplicate[row.image_id])
            )
        elif row.image_id in answer.taken or row.image_id in seen:
            msg = f'image {row.image_id} no longer names these bytes (an imohash collision was stored first); retry'
            group.outcomes[i] = _failed(ctx, msg, ERROR_KIND_BULK_INDEX)
        elif row.image_id in answer.unframed:
            msg = 'the engine answered no frame, decode route or key for this photo'
            group.outcomes[i] = _failed(ctx, msg, ERROR_KIND_BULK_INDEX)
        elif row.image_id in answer.changed:
            group.outcomes[i] = _changed_meanwhile(ctx)
        elif row.image_id in answer.raced:
            msg = f'image {row.image_id} was stored meanwhile; retry'
            group.outcomes[i] = _failed(ctx, msg, ERROR_KIND_BULK_INDEX)
        elif row.image_id in answer.over_quota:
            group.outcomes[i] = _failed(
                ctx, ACCOUNT_REFUSALS['quota_exceeded'], ERROR_KIND_QUOTA_EXCEEDED
            )
        elif row.image_id in answer.lost:
            msg = f'the kept original of image {row.image_id} was erased meanwhile; upload it again'
            group.outcomes[i] = _failed(ctx, msg, ERROR_KIND_BULK_INDEX)
        else:
            group.photo_keys[i] = answer.stored[row.image_id]
            group.inserted.add(i)
            if row.image_id != content_image_id(ctx.imohash):
                IMOHASH_COLLISIONS.inc()
                logger.warning('exact_key_imohash_collision', image_id=row.image_id)
        if isinstance(row, NewPhoto):
            seen.add(row.image_id)


async def _find_stored(session: AsyncSession, project: uuid.UUID, group: _Group) -> None:
    """The keys of the stored photos the group attaches objects to (a re-detect, an import)."""
    old = [i for i in group.live() if not group.prepared[i].ctx.created]
    found = await photo_keys_by_image_id(
        session, project, [group.prepared[i].ctx.image_id for i in old]
    )
    for i in old:
        ctx = group.prepared[i].ctx
        if ctx.image_id in found:
            group.photo_keys[i] = found[ctx.image_id]
        else:
            group.outcomes[i] = _failed(
                ctx, f'image {ctx.image_id} is no longer stored', ERROR_KIND_BULK_INDEX
            )


def _stored_outcome(
    p: PreparedImage,
    attached: AttachOutcome,
    created: set[int],
    *,
    refreshed: bool,
    human_kept: int,
) -> IndexOutcome:
    items = p.items
    crop_ids = [attached.item_ids[cid] for cid in p.cids]
    made = [attached.item_ids[cid] for cid in p.cids if attached.item_keys[cid] in created]
    return IndexOutcome(
        result=_result(
            p.ctx,
            'success',
            image_id=p.ctx.image_id,
            n_crops=len(items),
            n_embedded=sum(it.embedding_state == EMBEDDED for it in items),
            n_not_embedded=sum(it.embedding_state != EMBEDDED for it in items),
            n_embed_failed=sum(it.embedding_state == FAILED for it in items),
            crops_created=len(made),
            crops_updated=len(items) - len(made),
            detector_errors=p.detector_errors,
            refreshed=refreshed,
            human_geometry_kept=human_kept,
        ),
        crop_ids=crop_ids,
        created_ids=made,
        removed=len(attached.deleted),
    )


def _exported_edits(group: _Group) -> dict[int, dict[str, Any]]:
    """The edits an OpenProcessor sidecar carried for each photo of this group (a library only). Only
    a photo that was new when the request met it has a capture, and so edits: a photo already held is
    never read for a sidecar. A rerun of the group after a failed import finds the photo held but its
    capture still carries the edits, and the import is idempotent (:func:`operation_id`)."""
    found: dict[int, dict[str, Any]] = {}
    if not is_library():
        return found
    for i in sorted(group.photo_keys):
        capture = group.prepared[i].ctx.capture
        # a refreshed photo's edits are the database's: an edit made in another app does not re-import a sidecar
        if i not in group.refreshed and capture is not None and capture.exported_edits:
            found[group.photo_keys[i]] = capture.exported_edits
    return found


async def _store_group(
    session: AsyncSession,
    service: CurationIngestService,
    project: uuid.UUID,
    prepared: Sequence[PreparedImage],
    policy: str | None,
) -> tuple[list[IndexOutcome], dict[int, dict[str, Any]], list[str]]:
    """The group's transaction (the module text's steps, in that order), the sidecar edits of
    the photos it stored new, for :func:`_commit` to import once the group is committed, and the old content hash of
    each refreshed camera RAW, whose kept picture :func:`_commit` forgets then."""
    lock_key = current_project_key()
    spaces = await write_spaces(session, project, lock_key, library=is_library())
    context = await fold_context(session, project)
    group = _Group(prepared)
    detectors = await detector_analysers(session, service, prepared)
    open_vocab = await open_vocab_analysers(session, prepared)
    renditions = await renditions_analyser(session)
    reader = await capture_analyser(session)
    imported = await import_analysers(session, prepared)
    classified = await classify_analysers(session, prepared)
    names = registry_name_index(service.registry) if classified else {}
    _refuse_unknown_origins(group, detectors, open_vocab, imported)
    await _insert_new(session, project, lock_key, group)
    await _find_stored(session, project, group)
    exported = _exported_edits(group)
    before = await revisions_before(session, project, group)
    replaced = replaced_photos(group)
    await delete_replaced(session, list(profile_settings(service)), replaced)
    results, captures, ledger = photo_rows(group, policy, renditions=renditions, reader=reader)
    if group.refreshed and policy is not None:  # a changed file keeps what a person set
        captures = await keep_person_set(session, project, captures, policy=policy)
    found = {
        group.photo_keys[i]: found_objects(
            prepared[i],
            detectors,
            open_vocab.get(i),
            imported.get(i),
            suggestions=Suggestions(classified[i], names) if i in classified else None,
        )
        for i in group.photo_keys
    }
    attached = await attach(
        session,
        project,
        sorted(found),
        found,
        context,
        lock_key=lock_key,
        results=results,
        capture=captures,
    )
    await write_vectors(
        session, project, lock_key, spaces, group, attached, before,
        frame_off=not service.recipe.runs('embed_frame'),
    )  # fmt: skip
    if service.recipe.stage('clustering'):
        await place_created(session, project, group, attached)
    if service.recipe.stage('region'):
        await seed_region_stage(
            session,
            project,
            [*new_items(prepared, group, attached), *kept_items(prepared, group, attached)],
            context,
        )
    ledger += await pose_ledger(session, group, detectors, pose_on=service.recipe.runs('pose'))
    ledger += await classify_ledger(
        session,
        group,
        classified,
        grown=grown_photos(group, attached),
        classify_on=service.recipe.runs('classify_crops'),
    )
    if not service.recipe.runs('detect'):
        skipped = await main_detector_analyser(session, service)
        ledger += [
            LedgerEntry(group.photo_keys[i], 'detector', skipped, 'skipped', STAGE_OFF_REASON)
            for i in group.inserted
        ]
    else:
        # a stored photo the detector ran on now (a re-run) is no longer one stored with detect off
        stored_before = [
            group.photo_keys[i] for i in sorted(group.photo_keys) if i not in group.inserted
        ]
        await clear_stage_off(session, project, stored_before, 'detector')
        if (main := detectors.get(detector_identity(service.profile))) is not None:
            ledger += [
                LedgerEntry(group.photo_keys[i], 'detector', main, 'done') for i in group.inserted
            ]
    if spaces.face is not None:
        await forget_old_faces(session, project, lock_key, group.faces)
        ledger += await store_library(
            session,
            project,
            lock_key,
            spaces.face,
            library_photos(group),
            replacing=bool(group.faces),
        )
    elif service.recipe.runs_face_traits():
        await store_workspace_faces(
            session,
            project,
            library_photos(group, with_refreshed=True),
            refreshed=frozenset(group.photo_keys[i] for i in group.refreshed),
        )
    ledger += await pending_marks(
        session, project, exported
    )  # cleared by the import after the commit
    await record_ledger(session, project, ledger)
    created = set(attached.created)
    held = await held_items(session, group, attached)
    for i in sorted(group.photo_keys):
        group.outcomes[i] = _stored_outcome(
            prepared[i],
            attached,
            created,
            refreshed=i in group.refreshed,
            human_kept=held.get(i, 0),
        )
    stored = [group.outcomes[i] for i in sorted(group.photo_keys)]
    made = [(cid, o.result.image_id) for o in stored for cid in o.created_ids]
    items = sorted({cid for o in stored for cid in o.crop_ids})
    images = sorted(prepared[i].ctx.image_id for i in group.inserted)
    if items:
        await enqueue_pending(session, project, 'item', items, 'added')
    if images:
        await enqueue_pending(session, project, 'image', images, 'added')
    await apublish_crops_created(made, session=session)
    if images or group.refreshed:
        await announce_library_changed(session, project, added=len(images))
    outcomes = [group.outcomes[i] for i in range(len(prepared))]
    return outcomes, exported, stale_raw_previews(list(group.refreshed.values()))


async def _commit(
    service: CurationIngestService,
    project: uuid.UUID,
    prepared: Sequence[PreparedImage],
    policy: str | None,
) -> list[IndexOutcome]:
    async with async_session_factory()() as session, project_tx(session, project):
        outcomes, exported, stale = await _store_group(session, service, project, prepared, policy)
    await forget_old_raw_previews(stale)
    if exported:  # after the commit: the import's own transactions never nest in the group's
        await import_after_commit(project, exported)
    return outcomes


async def commit_group(
    service: CurationIngestService, prepared: Sequence[PreparedImage]
) -> list[IndexOutcome]:
    """Store a group of prepared photos in one transaction (the module text); one outcome per
    photo, in order. The caller resolved the group's classes first. The transaction awaits nothing
    but PostgreSQL, never the engine. A database failure of the group (not of the connection) runs
    it again photo by photo, counted in ``op_ingest_batch_fallback_total{stage="claim"}``; a photo
    whose own transaction fails ends ``failed`` (``bulk_index``)."""
    if not prepared:
        return []
    project = await bound_project_id()  # before the session: never two connections held at once
    located = any(p.ctx.created and p.ctx.capture is not None for p in prepared)
    policy = await service.location_policy() if located else None
    with stage_timer('claim'):  # the group transaction's stage, as before the record
        try:
            return await _commit(service, project, prepared, policy)
        except _DATABASE_DOWN:
            raise
        except SQLAlchemyError as exc:
            if len(prepared) == 1:
                logger.error(
                    'ingest_commit_failed', path=prepared[0].ctx.image_path, error=str(exc)
                )
                return [_failed(prepared[0].ctx, str(exc), ERROR_KIND_BULK_INDEX)]
            count_batch_fallback('claim', exc)
            logger.warning(
                'ingest_commit_fell_back', n_photos=len(prepared), error=type(exc).__name__
            )
    outcomes: list[IndexOutcome] = []
    for p in prepared:
        try:
            [outcome] = await _commit(service, project, [p], policy)
        except _DATABASE_DOWN:
            raise
        except SQLAlchemyError as exc:
            logger.error('ingest_commit_failed', path=p.ctx.image_path, error=str(exc))
            outcome = _failed(p.ctx, str(exc), ERROR_KIND_BULK_INDEX)
        outcomes.append(outcome)
    return outcomes


async def index_items(
    service: CurationIngestService,
    ctx: ImageContext,
    items: list[DetectedItem],
    *,
    detector_errors: list[DetectorError] | None = None,
    open_vocab: OpenVocabOrigin | None = None,
    import_origin: ImportOrigin | None = None,
    replaces: Replaces | None = None,
    pose: PoseOrigin | None = None,
    video_still: VideoStillOrigin | None = None,
) -> IndexOutcome:
    """Embed, score and store ``items`` (and the photo, when ``ctx.created``) for one decoded
    image: a group of one through :func:`commit_group`. ``open_vocab`` names the run when an
    open-vocabulary run found the items; ``import_origin`` the dataset import that brought some
    of them (their box origin is its pair); ``replaces`` the earlier output of a re-run that the
    stored photo loses first; ``pose`` the pose model whose people are among the items;
    ``video_still`` the finders of the boxes when the photo is a kept still of a video."""
    await require_encoder_for(*encoder_targets())
    prepared = await prepare_image(
        service,
        ctx,
        items,
        detector_errors=detector_errors,
        open_vocab=open_vocab,
        import_origin=import_origin,
        replaces=replaces,
        pose=pose,
        video_still=video_still,
    )
    if isinstance(prepared, IndexOutcome):
        return prepared
    [outcome] = await commit_group(service, [prepared])
    return outcome


__all__ = [
    'IMPORT_ANALYSER_NAME',
    'ImageContext',
    'ImportOrigin',
    'IndexOutcome',
    'OpenVocabOrigin',
    'PreparedImage',
    'Replaces',
    'VideoStillOrigin',
    'commit_group',
    'index_items',
    'prepare_image',
]
