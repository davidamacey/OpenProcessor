"""The index half of ingest: everything after a detector (or a dataset) has produced items for one
decoded image, up to the record.

:class:`~src.services.curation.ingest.CurationIngestService` splits one image's ingest into
``ingest_image`` (decode, dedup, image identity) and :func:`index_items` (this module): per-crop
and whole-frame PE vectors, blur quality, the object ids, then :func:`commit_group`, which stores a
group of photos in ONE transaction of the bound project or none of it (15a section 7):

1. the analysers the rows name (each detector of a box-origin pair, the open-vocabulary run that
   found a photo's objects, the renditions table, the capture reader), before any lock; an object
   of any other origin fails its photo;
2. the ``imohash`` locks of the new photos (rank 3), sorted;
3. a stored photo with the same SHA-256 answers ``duplicate``; an id another photo took meanwhile
   (an ``imohash`` collision stored first) fails that photo, a retry resolves it;
4. the original-hash locks (``LIBRARY_ORIGINAL_HASH``) of the photos it inserts, then the photo rows.
   The original was kept in the store before this transaction (the upload's ``keep``, combine's
   ``place_files``), so an erase of the same bytes may have forgotten it in between: under the lock
   each kept original is looked up in the store, and a photo whose original is gone is not stored
   (it fails, a new upload keeps it again), so no row ever names a removed original; a library's
   new photos get their two face ledger rows ``pending`` beside them (INTERFACE section 7);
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

import numpy as np
from sqlalchemy.exc import OperationalError, SQLAlchemyError, TimeoutError as PoolTimeoutError

from src.clients.photo_path import get_photo_path_client
from src.clients.photo_path_errors import PhotoPathCallError, PhotoPathError
from src.config.project_context import current_project, current_project_key
from src.core.logging import get_logger
from src.db.repos.analysers import LedgerEntry, record_ledger, renditions_analyser
from src.db.repos.embedding_spaces import list_spaces
from src.db.repos.items import item_keys_of_photos
from src.db.repos.photos import (
    NewPhoto,
    PhotoIdentity,
    insert_photos,
    lock_imohashes,
    lock_original_hashes,
    photo_keys_by_image_id,
    photos_by_sha256,
)
from src.db.repos.placements import NewMembership, insert_memberships
from src.db.repos.reindex_reads import current_revisions
from src.db.repos.results import ResultWrite
from src.db.repos.state import tally_placements
from src.db.repos.vectors import VectorRow, insert_vectors, missing_vector_tables, record_gaps
from src.db.session import async_session_factory, project_tx
from src.domain.account_words import ACCOUNT_REFUSALS
from src.domain.embedding_spaces import Role, Target
from src.domain.embedding_state import EMBEDDED, FAILED
from src.domain.storage_keys import STORE_ROOT, original_sha
from src.domain.tallies import Membership
from src.services.accounts import quota
from src.services.clustering.assign import place_new
from src.services.config_store.bound_project import bound_project_id
from src.services.curation.ingest_detector_items import detector_identity
from src.services.curation.ingest_library import (
    LibraryPhoto,
    encoder_targets,
    is_library,
    pending_face_work,
    store_library,
)
from src.services.curation.ingest_models import (
    ERROR_KIND_BLUR,
    ERROR_KIND_BULK_INDEX,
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
    detector_analysers,
    found_objects,
    import_analysers,
    open_vocab_analysers,
    origin_analyser,
    profile_settings,
)
from src.services.curation.ingest_policy import select_for_embedding
from src.services.curation.ingest_region_seed import seed_region_stage
from src.services.curation.ingest_rerun import Replaces, delete_replaced, redo_moved
from src.services.curation.item_doc import DetectedItem, detector_crop_id
from src.services.curation.ops_metrics import count_batch_fallback
from src.services.detection.geometry import bbox_norm as _bbox_norm_fn
from src.services.embedding_spaces.encoder_guard import require_encoder_for
from src.services.events.publish import apublish_crops_created
from src.services.library.metadata.sidecar_import import import_after_commit, pending_marks
from src.services.near_duplicates.content_key import IMOHASH_COLLISIONS, content_image_id
from src.services.near_duplicates.pending import enqueue_pending
from src.services.record.attach import attach
from src.services.record.context import fold_context
from src.services.rejections import rejection
from src.services.source_backfill.capture import capture_analyser, capture_row
from src.utils.retry import TRITON_CALL_ERRORS
from src.utils.stage_timing import stage_timer


# What the Laplacian-variance maths raises: a missing engine frame, a degenerate frame.
BLUR_ERRORS = (ValueError, ArithmeticError)

#: Failures of the whole connection, not of a photo: the 503 handlers answer them.
_DATABASE_DOWN = (PoolTimeoutError, OperationalError)


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.embedding_spaces import SpaceRow
    from src.db.repos.library_files import StoredAtKey
    from src.domain.capture_metadata import CaptureMetadata
    from src.domain.content_ref import ContentRef
    from src.services.clustering.assign import Placement
    from src.services.curation.ingest import CurationIngestService
    from src.services.curation.ingest_gpu_decode import GpuDecodeFrame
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


async def place_vectors(item_ids: Sequence[str], vectors: np.ndarray) -> list[Placement]:
    """Place items by the serving partition's prototypes (4F ``assign.place_new``) in a read of
    their own; empty when the project has no serving partition for the item target. A failure of
    the read refuses the call: a placement that silently vanished would leave an item looking
    unclustered. This is the re-embed pass's read."""
    project = await bound_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        return await place_new(
            session, project=project, target='item', item_ids=item_ids, vectors=vectors
        )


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
    encoder raised) or the policy's skip state. Only selected crops reach the
    encoder; a skipped item keeps no vector of any kind."""
    states = select_for_embedding(items, service.policy.embedding, width, height)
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
    except TRITON_CALL_ERRORS as exc:
        logger.warning('ingest_embed_crops_failed', path=image_path, error=str(exc))
    for i in wanted:
        items[i].embedding_state = EMBEDDED if items[i].pe_embedding is not None else FAILED


async def _whole_frame_vector(service: CurationIngestService, ctx: ImageContext) -> Any:
    """The image's whole-frame vector, or ``None`` for detection only (mode ``none``
    stores no vector of any kind; the GPU decode computes this one in its single pass
    and it is dropped here) or when the encoder fails."""
    if service.policy.embedding.mode == 'none':
        return None
    try:
        return ctx.require_frame().whole_embedding
    except TRITON_CALL_ERRORS as exc:
        logger.warning('ingest_embed_whole_frame_failed', path=ctx.image_path, error=str(exc))
        return None


@dataclass
class PreparedImage:
    """One image with everything computed before its record is written: vectors, blur, ids."""

    ctx: ImageContext
    items: list[DetectedItem]
    cids: list[str]
    bnorms: list[list[float]]
    full_var: float
    box_vars: list[float | None]
    whole_frame_embedding: Any
    detector_errors: list[DetectorError]
    open_vocab: OpenVocabOrigin | None = None
    """The run that found the objects when it is an open-vocabulary run, not a detector."""
    import_origin: ImportOrigin | None = None
    """The import that brought some of the objects (its boxes sit beside the detector's)."""
    replaces: Replaces | None = None
    """What a re-run replaces on this stored photo (``ctx.created`` is False)."""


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


async def prepare_image(
    service: CurationIngestService,
    ctx: ImageContext,
    items: list[DetectedItem],
    *,
    detector_errors: list[DetectorError] | None = None,
    open_vocab: OpenVocabOrigin | None = None,
    import_origin: ImportOrigin | None = None,
    replaces: Replaces | None = None,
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
        detector_errors or [], open_vocab, import_origin, replaces,
    )  # fmt: skip


def project_predates_record(slug: str) -> Exception:
    """The refusal for a project made before the record store (it has no vector tables)."""
    return rejection(
        409,
        'project_predates_record',
        f'project {slug!r}: this project predates the record store: create a new project and '
        'ingest again',
    )


@dataclass(frozen=True)
class _Spaces:
    item: SpaceRow
    frame: SpaceRow | None
    face: SpaceRow | None = None
    """A library's face space; ``None`` for a workspace project."""


async def _write_spaces(
    session: AsyncSession, project: uuid.UUID, lock_key: int, *, library: bool = False
) -> _Spaces:
    """The primary item and frame spaces ingest writes (and a library's face space); refuses a
    project without their tables."""
    live = await list_spaces(session, project, live_only=True)
    primary = {s.target: s for s in live if s.role is Role.PRIMARY}
    item = primary.get(Target.ITEM)
    slug = current_project().record.slug
    if item is None:
        raise project_predates_record(slug)
    frame = primary.get(Target.FRAME)
    face = primary.get(Target.FACE) if library else None
    if library and face is None:
        raise project_predates_record(slug)
    wanted = [item] + [s for s in (frame, face) if s is not None]
    if await missing_vector_tables(session, lock_key, wanted):
        raise project_predates_record(slug)
    return _Spaces(item, frame, face)


def _new_photo(p: PreparedImage) -> NewPhoto | None:
    """The photo row of a new image; ``None`` when the engine's answer lacks the frame or key."""
    ctx, frame = p.ctx, p.ctx.require_frame()
    if frame.frame is None or frame.storage_key is None or ctx.decode_route is None:
        return None
    return NewPhoto(
        image_id=ctx.image_id,
        imohash=bytes.fromhex(ctx.content.imohash),
        content_sha256=bytes.fromhex(ctx.content.sha256),
        storage_key=frame.storage_key,
        size_bytes=ctx.content.size,
        width=ctx.width,
        height=ctx.height,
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


async def store_new_photos(
    session: AsyncSession,
    project: uuid.UUID,
    lock_key: int,
    rows: Sequence[NewPhoto],
    unframed: Sequence[PhotoIdentity] = (),
    *,
    owner_quota: bool = False,
) -> PhotoStore:
    """Steps 2 to 4 of the module text: the imohash locks, the SHA-256 duplicate check, the taken-id
    check, the original-hash locks and the insert. A row whose image id an earlier row of the call
    already has is left out of every answer: the caller decides that repeat. An ``unframed``
    photo (the engine gave no row to store) goes through the duplicate and taken checks only, so a
    duplicate or taken one is reported as that before it is refused for its missing frame.

    ``owner_quota`` (the ingest of a batch, not a combine) admits the rows that name a stored original against
    the owner's quota in this transaction, just before the insert, and leaves the rest in ``over_quota``.

    On a bound library each stored photo gets its ``face_detector`` and ``face_grouping`` ledger
    rows ``pending`` here, in the caller's transaction: this is the one product path that adds a
    photo to a library (``tests/library/test_library_photo_writers.py`` pins its callers). A video
    gets ``face_detector`` only; its ``face_grouping`` row comes when its analysis finishes."""
    every: list[PhotoIdentity] = [*rows, *unframed]
    await lock_imohashes(session, project, sorted({r.imohash.hex() for r in every}))
    held = await photos_by_sha256(session, project, [r.content_sha256 for r in every])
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
    raced = {r.image_id for r in fresh if r.image_id not in stored}
    return PhotoStore(
        stored=stored,
        duplicate=duplicate,
        taken=taken,
        raced=raced,
        lost=lost,
        over_quota=over_quota,
        unframed={
            r.image_id for r in unframed if r.image_id not in duplicate and r.image_id not in taken
        },
    )


async def _insert_new(
    session: AsyncSession, project: uuid.UUID, lock_key: int, group: _Group
) -> None:
    """The group's new photos through :func:`store_new_photos`, each answer mapped to its outcome."""
    asked: dict[int, PhotoIdentity] = {}
    for i in (i for i in group.live() if group.prepared[i].ctx.created):
        p = group.prepared[i]
        asked[i] = _new_photo(p) or PhotoIdentity(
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
    )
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


def _photo_rows(
    group: _Group, policy: str | None, *, renditions: int, reader: int
) -> tuple[list[ResultWrite], list[dict[str, Any]], list[LedgerEntry]]:
    """The ``photo_derivatives`` and ``photo_capture`` rows of the new photos, and their ledger."""
    derivatives: list[dict[str, Any]] = []
    captures: list[dict[str, Any]] = []
    ledger: list[LedgerEntry] = []
    for i in sorted(group.inserted):
        ctx, key = group.prepared[i].ctx, group.photo_keys[i]
        frame = ctx.require_frame()
        derivatives.append(
            {
                'photo_key': key,
                'analyser_id': renditions,
                'thumbhash': frame.thumbhash,
                'aspect': ctx.width / ctx.height,
                'grid_key': frame.grid_key,
            }
        )
        ledger.append(LedgerEntry(key, 'renditions', renditions, 'done'))
        if ctx.capture is None or ctx.capture.parser is None or policy is None:
            ledger.append(LedgerEntry(key, 'capture_parser', reader, 'failed', 'unavailable'))
        else:
            captures.append(capture_row(ctx.capture, policy, photo_key=key, analyser_id=reader))
            ledger.append(LedgerEntry(key, 'capture_parser', reader, 'done'))
    results = [ResultWrite('photo_derivatives', derivatives)] if derivatives else []
    return results, captures, ledger


def _replaced_photos(group: _Group) -> dict[Replaces, list[int]]:
    """The stored photos of the group by what a re-run replaces on them (a new photo has none)."""
    by_replaces: dict[Replaces, list[int]] = {}
    for i, key in group.photo_keys.items():
        replaces = group.prepared[i].replaces
        if replaces is not None and i not in group.inserted:
            by_replaces.setdefault(replaces, []).append(key)
    return by_replaces


async def _revisions_before(
    session: AsyncSession, project: uuid.UUID, group: _Group
) -> dict[int, int]:
    """The box token of each item the group's stored photos already have, read before ``attach``:
    what a vector computed earlier stands against."""
    stored = [
        group.photo_keys[i]
        for i in group.live()
        if i in group.photo_keys and i not in group.inserted
    ]
    keys = await item_keys_of_photos(session, stored)
    return await current_revisions(session, project, Target.ITEM, keys)


async def _write_vectors(
    session: AsyncSession,
    project: uuid.UUID,
    lock_key: int,
    spaces: _Spaces,
    group: _Group,
    attached: AttachOutcome,
    before: Mapping[int, int],
    *,
    frame_mode_none: bool,
) -> None:
    """The vectors of the items created now and of the new photos; a gap for each that has none.
    A kept item of a stored photo whose box token moved since ``before`` (the machine gave it a new
    box) gets the run's vector against the new token, or loses its old one and gets a gap: a vector
    that stood for another box must never be served. A kept item whose box a person set keeps its
    token, so its vector stays."""
    created = set(attached.created)
    embedded: list[tuple[int, list[float]]] = []
    gaps: list[tuple[int, str]] = []
    kept: dict[int, tuple[list[float] | None, str]] = {}
    for i in sorted(group.photo_keys):
        p = group.prepared[i]
        for cid, item in zip(p.cids, p.items, strict=True):
            key = attached.item_keys[cid]
            reason = 'failed' if item.embedding_state == FAILED else 'not_selected'
            vector = None if item.pe_embedding is None else [float(v) for v in item.pe_embedding]
            if key in created:
                if vector is not None:
                    embedded.append((key, vector))
                else:
                    gaps.append((key, reason))
            elif key in before:
                kept[key] = (vector, reason)
    # stored against the token of the box the fold gave each item, so a later move makes it stale
    now = await current_revisions(
        session, project, Target.ITEM, [k for k, _ in embedded] + sorted(before)
    )
    vectors = [VectorRow(key, vector, now[key]) for key, vector in embedded]
    await insert_vectors(session, project, lock_key, spaces.item, vectors)
    gaps += await redo_moved(session, project, lock_key, spaces.item, kept, before, now)
    await record_gaps(session, project, spaces.item.id, gaps)
    if spaces.frame is None:
        return
    frames: list[VectorRow] = []
    frame_gaps: list[tuple[int, str]] = []
    for i in sorted(group.inserted):
        whole = group.prepared[i].whole_frame_embedding
        if whole is not None and len(whole):
            frames.append(VectorRow(group.photo_keys[i], [float(v) for v in whole]))
        else:
            frame_gaps.append(
                (group.photo_keys[i], 'not_selected' if frame_mode_none else 'failed')
            )
    await insert_vectors(session, project, lock_key, spaces.frame, frames)
    await record_gaps(session, project, spaces.frame.id, frame_gaps)


async def _place_created(
    session: AsyncSession, project: uuid.UUID, group: _Group, attached: AttachOutcome
) -> None:
    """Place the items created now in the serving partition of the item target: their membership rows
    are written in this transaction and counted in their clusters (``tally_placements``). Nothing when
    the project serves no partition, or none fitted to this embedding space; an item with no vector
    has nothing to place by."""
    created = set(attached.created)
    keys: list[int] = []
    vectors: list[Any] = []
    for i in sorted(group.photo_keys):
        p = group.prepared[i]
        for cid, item in zip(p.cids, p.items, strict=True):
            key = attached.item_keys[cid]
            if key in created and item.pe_embedding is not None:
                keys.append(key)
                vectors.append(item.pe_embedding)
    if not keys:
        return
    placements = await place_new(
        session,
        project=project,
        target='item',
        item_ids=[str(k) for k in keys],
        vectors=np.asarray(vectors, dtype=np.float32),
    )
    if not placements:
        return
    new = [
        NewMembership(p.partition_id, key, p.cluster_uid, p.state, p.score, p.margin)
        for key, p in zip(keys, placements, strict=True)
    ]
    await insert_memberships(session, project, new)
    await tally_placements(
        session,
        project,
        {
            m.item_key: [Membership(m.partition_id, m.cluster_uid, m.score)]
            for m in new
            if m.cluster_uid is not None
        },
    )


def _stored_outcome(p: PreparedImage, attached: AttachOutcome, created: set[int]) -> IndexOutcome:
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
        ),
        crop_ids=crop_ids,
        created_ids=made,
        removed=len(attached.deleted),
    )


def _new_items(
    prepared: Sequence[PreparedImage], group: _Group, attached: AttachOutcome
) -> list[tuple[int, DetectedItem]]:
    """``(item key, detected item)`` of each object whose item this call created."""
    created = set(attached.created)
    return [
        (attached.item_keys[cid], item)
        for i in sorted(group.photo_keys)
        for cid, item in zip(prepared[i].cids, prepared[i].items, strict=True)
        if attached.item_keys.get(cid) in created
    ]


def _library_photos(group: _Group) -> list[LibraryPhoto]:
    """The new photos of the group with the faces and text the engine answered; a photo whose
    frame carries no library answer gets no row (its two face ledger rows stay ``pending``, written
    by :func:`store_new_photos`)."""
    photos = []
    for i in sorted(group.inserted):
        ctx = group.prepared[i].ctx
        answer = ctx.require_frame().library
        if answer is not None:
            photos.append(
                LibraryPhoto(group.photo_keys[i], ctx.image_id, ctx.width, ctx.height, answer)
            )
    return photos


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
        if capture is not None and capture.exported_edits:
            found[group.photo_keys[i]] = capture.exported_edits
    return found


async def _store_group(
    session: AsyncSession,
    service: CurationIngestService,
    project: uuid.UUID,
    prepared: Sequence[PreparedImage],
    policy: str | None,
) -> tuple[list[IndexOutcome], dict[int, dict[str, Any]]]:
    """The group's transaction (the module text's steps, in that order), and the sidecar edits of
    the photos it stored new, for :func:`_commit` to import once the group is committed."""
    lock_key = current_project_key()
    spaces = await _write_spaces(session, project, lock_key, library=is_library())
    context = await fold_context(session, project)
    group = _Group(prepared)
    detectors = await detector_analysers(session, service, prepared)
    open_vocab = await open_vocab_analysers(session, prepared)
    renditions = await renditions_analyser(session)
    reader = await capture_analyser(session)
    imported = await import_analysers(session, prepared)
    _refuse_unknown_origins(group, detectors, open_vocab, imported)
    await _insert_new(session, project, lock_key, group)
    await _find_stored(session, project, group)
    exported = _exported_edits(group)
    before = await _revisions_before(session, project, group)
    await delete_replaced(session, list(profile_settings(service)), _replaced_photos(group))
    results, captures, ledger = _photo_rows(group, policy, renditions=renditions, reader=reader)
    found = {
        group.photo_keys[i]: found_objects(
            prepared[i], detectors, open_vocab.get(i), imported.get(i)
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
    await _write_vectors(
        session, project, lock_key, spaces, group, attached, before,
        frame_mode_none=(
            service.policy.embedding.mode == 'none'
            or not service.recipe.runs('embed_frame', default=True)
        ),
    )  # fmt: skip
    await _place_created(session, project, group, attached)
    await seed_region_stage(session, project, _new_items(prepared, group, attached), context)
    main = detectors.get(detector_identity(service.profile))
    if main is not None:
        ledger += [
            LedgerEntry(group.photo_keys[i], 'detector', main, 'done') for i in group.inserted
        ]
    if spaces.face is not None:
        ledger += await store_library(
            session, project, lock_key, spaces.face, _library_photos(group)
        )
    ledger += await pending_marks(
        session, project, exported
    )  # cleared by the import after the commit
    await record_ledger(session, project, ledger)
    created = set(attached.created)
    for i in sorted(group.photo_keys):
        group.outcomes[i] = _stored_outcome(prepared[i], attached, created)
    stored = [group.outcomes[i] for i in sorted(group.photo_keys)]
    new_items = [(cid, o.result.image_id) for o in stored for cid in o.created_ids]
    items = sorted({cid for o in stored for cid in o.crop_ids})
    images = sorted(prepared[i].ctx.image_id for i in group.inserted)
    if items:
        await enqueue_pending(session, project, 'item', items, 'added')
    if images:
        await enqueue_pending(session, project, 'image', images, 'added')
    await apublish_crops_created(new_items, session=session)
    return [group.outcomes[i] for i in range(len(prepared))], exported


async def _commit(
    service: CurationIngestService,
    project: uuid.UUID,
    prepared: Sequence[PreparedImage],
    policy: str | None,
) -> list[IndexOutcome]:
    async with async_session_factory()() as session, project_tx(session, project):
        outcomes, exported = await _store_group(session, service, project, prepared, policy)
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
) -> IndexOutcome:
    """Embed, score and store ``items`` (and the photo, when ``ctx.created``) for one decoded
    image: a group of one through :func:`commit_group`. ``open_vocab`` names the run when an
    open-vocabulary run found the items; ``import_origin`` the dataset import that brought some
    of them (their box origin is its pair); ``replaces`` the earlier output of a re-run that the
    stored photo loses first."""
    await require_encoder_for(*encoder_targets())
    prepared = await prepare_image(
        service,
        ctx,
        items,
        detector_errors=detector_errors,
        open_vocab=open_vocab,
        import_origin=import_origin,
        replaces=replaces,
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
    'commit_group',
    'index_items',
    'place_vectors',
    'prepare_image',
    'project_predates_record',
]
