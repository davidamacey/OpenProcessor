"""The human-act service: what every person's act on the record goes through (15c section 3, 15a 3.5 and 7).

One act is one ``label_operations`` row, opened first (:func:`open_operation`, lock rank 1), and its
claims, written in chunks of :data:`CHUNK` items (:func:`write_act`; :func:`run_act` is the two). A chunk (:func:`write_chunk`) runs inside the
caller's transaction (``project_tx``) and never commits: it takes the item locks in the plan's order
(rank 6, the same scope ``apply`` will take), reads the items as the person's act sees them
(:class:`Seen`, the fold of the committed record), lets the act's builder turn each into claims
(:class:`Act`), and hands them to :func:`~src.services.record.apply.apply`, which appends them, folds
the items and stores the state. A chunk replayed after a crash appends nothing twice: the claim's
unique key is (operation, kind, subject) (``claims.append_claims``, ``ON CONFLICT DO NOTHING``).

The builders are the pure functions of :mod:`src.domain.claim_builders` and
:mod:`src.domain.claim_builders_region`; a route or a job body supplies the callable that picks one
and the guards that refuse (an unknown class, a stale revision). Events of the chunk are rows in the
same transaction (``insert_events_async``: one statement per chunk; the listener's tick delivers them
after the commit, as ``publish.py`` documents).

The gallery acts (a library's favourite, hide, archive, trash, album, keyword, person and face
decisions) go through the same operation rows and chunks in the section "The gallery" below, with
:func:`~src.services.record.apply.apply_gallery` in place of ``apply``: they lock entities, photos
and faces, never items.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from itertools import batched
from typing import TYPE_CHECKING, Any

from sqlalchemy.exc import IntegrityError

from src.config.project_context import current_project_key
from src.db.params import chunked
from src.db.repos.claims import changed_since_asked, live_claims_of_operation
from src.db.repos.entities import lock_entities
from src.db.repos.events import insert_events_async
from src.db.repos.faces import face_keys_by_id, face_refs, lock_faces
from src.db.repos.fold_load import load_item_inputs, load_registry
from src.db.repos.gallery_state import entity_revisions
from src.db.repos.items import (
    item_keys_by_crop_id,
    item_keys_of_photos,
    lock_items,
    photo_keys_of_items,
)
from src.db.repos.person_faces import lock_person_assign
from src.db.repos.photo_locks import lock_photos
from src.db.repos.photo_state import photo_revisions
from src.db.repos.records import (
    RecordNotFoundError,
    create_label_operation,
    get_label_operation,
    lock_label_operation_status,
    new_label_operation_id,
    prune_label_operations,
    save_label_operation,
)
from src.db.repos.state import load_ranks
from src.db.session import async_session_factory, project_tx
from src.domain.claim_builders import ItemView, withdraw_claim
from src.domain.claim_kinds import SubjectKind
from src.domain.fold import fold_item
from src.domain.fold_class import chosen_detection, present_opinions
from src.domain.later_changes import CHANGE_KINDS, is_queued_change, without_changed
from src.domain.library_operations import (
    LIBRARY_BULK_OPS_KEEP,
    LIBRARY_OPERATION_KINDS,
    LIBRARY_SINGLE_OPS_KEEP,
    MACHINE_WRITER_CAPS,
    PERSON_OPERATION_KINDS,
)
from src.services.record.apply import (
    ApplyOutcome,
    GalleryOutcome,
    apply,
    apply_gallery,
    gallery_scope,
)
from src.services.record.context import fold_context
from src.utils.timeutil import now_iso


if TYPE_CHECKING:
    import uuid
    from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.results import ResultWrite
    from src.domain.claim_payloads import HiddenOpinion
    from src.domain.claims import ClaimDraft
    from src.domain.fold_gallery_state import FaceRef
    from src.domain.fold_state import ItemFold, ItemState
    from src.domain.results import ItemInputs
    from src.services.record.apply import FoldContext
    from src.tasks.runtime.context import JobContext

CHUNK = 1000
"""Items per transaction of a bulk act (15a section 7): small enough that the item locks are held
for milliseconds, large enough that the claim insert and the state update are one statement each."""

LABEL_OPS_KEEP = 200
"""Bulk operations kept per project; the oldest are pruned when a new one is opened."""

SINGLE_LABEL_OPS_KEEP = 1000
"""Single label writes kept per project, counted apart from the bulk operations so that a run of
single labels never evicts a bulk one (15a section 3.5, m4). Their claims stay: ``claims.op_id``
has no foreign key."""

HUMAN_LABEL_WRITER = 'human:label_crop'
HUMAN_DISCARD_WRITER = 'human:discard_crop'
HUMAN_UNLABEL_WRITER = 'human:unlabel_crop'
VLM_DISMISS_WRITER = 'human:vlm_dismiss'
PROBE_DISMISS_WRITER = 'human:probe_dismiss'
REVIEW_DISMISS_WRITER = 'human:review_dismiss'
REVIEW_UNDISMISS_WRITER = 'human:review_undismiss'
UNDO_WRITER = 'human:undo_crop'
LIBRARY_WRITER = 'human:library'
"""``created_by`` of a library act on many subjects: the library's bulk cap prunes it."""
LIBRARY_ONE_WRITER = 'human:library_one'
"""``created_by`` of a library act on one subject: a one-photo heart never evicts a bulk act."""

SINGLE_ACT_WRITERS = frozenset(
    {
        LIBRARY_ONE_WRITER,
        HUMAN_LABEL_WRITER,
        HUMAN_DISCARD_WRITER,
        HUMAN_UNLABEL_WRITER,
        VLM_DISMISS_WRITER,
        PROBE_DISMISS_WRITER,
        REVIEW_DISMISS_WRITER,
        REVIEW_UNDISMISS_WRITER,
        UNDO_WRITER,
    }
)
"""``created_by`` of the one-item acts of a person; their rows are the ones the single cap prunes."""

CROP_CLASSIFIED = 'crop.classified'


@dataclass(frozen=True)
class Seen:
    """One item as the person's act sees it, read under the item lock."""

    key: int
    view: ItemView
    inputs: ItemInputs
    fold: ItemFold

    @property
    def state(self) -> ItemState:
        return self.fold.state

    def hidden(self) -> tuple[HiddenOpinion, ...]:
        """Every machine result present now: what a clear of the class records (Q10)."""
        return present_opinions(self.inputs)


@dataclass(frozen=True)
class Act:
    """What an act writes on one item. Nothing at all (the default) is a refusal by the act's own
    rule: the item is skipped and counted, never an error of the chunk."""

    claims: Sequence[ClaimDraft] = ()
    results: Sequence[ResultWrite] = ()
    classified: Mapping[str, Any] | None = None
    """The ``crop.classified`` event of the item (``class_id``, ``class_name``, ``class_source``;
    ``crop_id`` is added), or ``None`` when the act changes no class."""

    @property
    def empty(self) -> bool:
        return not self.claims and not self.results


type Builder = Callable[[Seen], Act]
type BuilderFor = Callable[[AsyncSession, str], Awaitable[Builder]]
"""Makes the act's builder inside the chunk's transaction, for the operation's id."""


@dataclass(frozen=True)
class ChunkOutcome:
    written: tuple[int, ...] = ()
    """Items the builder wrote something for (claims appended, or a replayed chunk's no-ops)."""
    skipped: tuple[int, ...] = ()
    """Items that exist and for which the builder wrote nothing."""
    missing: tuple[int, ...] = ()
    """Requested items that no longer exist (deleted while the person decided): skip, or 404."""
    applied: ApplyOutcome | None = None
    """What ``apply`` did; ``None`` when no item had anything to write."""
    appended: int = field(default=0)
    """Claims inserted now; zero for a replay of a chunk."""


async def open_operation(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    kind: str,
    created_by: str,
    params: Any,
    op_id: uuid.UUID | None = None,
    job_id: uuid.UUID | None = None,
    dataset_import_id: uuid.UUID | None = None,
) -> uuid.UUID:
    """Write the operation's row (status ``writing``) before any claim, and prune the oldest rows
    beyond the caps of the opened kind's family (the library's own caps, or labelling's: neither
    family evicts the other; in the library a rule's runs and an import's batches are capped apart
    from a person's acts by their writer, :data:`MACHINE_WRITER_CAPS`). The claims carry its id as ``op_id``; the id is taken first when the
    caller needs it to build them (``new_label_operation_id``)."""
    key = op_id if op_id is not None else await new_label_operation_id(session)
    await create_label_operation(
        session,
        project,
        kind=kind,
        created_by=created_by,
        params=params,
        op_id=key,
        job_id=job_id,
        dataset_import_id=dataset_import_id,
    )
    if kind in LIBRARY_OPERATION_KINDS:
        await prune_label_operations(
            session,
            project,
            keep=LIBRARY_BULK_OPS_KEEP,
            single_keep=LIBRARY_SINGLE_OPS_KEEP,
            single_writers=SINGLE_ACT_WRITERS,
            kinds=LIBRARY_OPERATION_KINDS,
            machine_caps=MACHINE_WRITER_CAPS,
        )
    else:
        await prune_label_operations(
            session,
            project,
            keep=LABEL_OPS_KEEP,
            single_keep=SINGLE_LABEL_OPS_KEEP,
            single_writers=SINGLE_ACT_WRITERS,
            exclude_kinds=LIBRARY_OPERATION_KINDS,
        )
    return key


async def undo_started(session: AsyncSession, project: uuid.UUID, op_id: uuid.UUID) -> bool:
    """A person's undo of the operation has begun, so a writer that is still going writes nothing
    more. Takes the row lock :func:`_start_undo` takes: a chunk commits before the undo's walk, which
    then withdraws it, or not at all. The caller's transaction takes it before its subjects."""
    status = await lock_label_operation_status(session, project, op_id)
    return status in ('undoing', 'undone')


async def lock_scope(session: AsyncSession, keys: Sequence[int], *, ranked: bool) -> list[int]:
    """Lock the items an act writes, in the scope ``apply`` will use, and return the keys that exist.

    A rank-changing act (a drawn item, geometry, exclude, restore, a withdraw), or an item with no
    state row yet, ranks the whole photo, so every sibling is locked together in ascending order;
    taking only the named items first and the siblings in ``apply`` would go back within rank 6
    and could deadlock (15a section 7)."""
    wanted = sorted(set(keys))
    if not wanted:
        return []
    if not ranked:
        ranked = set(await load_ranks(session, wanted)) != set(wanted)
    if ranked:
        photos = await photo_keys_of_items(session, wanted)
        locked = await lock_items(session, await item_keys_of_photos(session, photos))
    else:
        locked = await lock_items(session, wanted)
    held = set(locked)
    return [k for k in wanted if k in held]


def _view(inputs: ItemInputs, fold: ItemFold) -> ItemView:
    machine = chosen_detection(inputs.detections)
    return ItemView(
        crop_id=inputs.item.crop_id,
        photo_key=inputs.item.photo_key,
        frame=inputs.frame,
        bbox=fold.state.bbox,
        machine_bbox=None if machine is None else machine.bbox,
    )


async def see_items(
    session: AsyncSession, project: uuid.UUID, keys: Sequence[int], *, context: FoldContext
) -> dict[int, Seen]:
    """The fold of each existing item's committed record. Called under the item locks, so no other
    writer changes what is read before the claims are appended."""
    loaded = await load_item_inputs(session, keys, text_consensus=context.text_consensus)
    registry = await load_registry(session, project)
    seen: dict[int, Seen] = {}
    for key in sorted(loaded):
        inputs = loaded[key].inputs
        fold = fold_item(inputs, registry, context.settings)
        if fold is not None:
            seen[key] = Seen(key, _view(inputs, fold), inputs, fold)
    return seen


async def write_chunk(
    session: AsyncSession,
    project: uuid.UUID,
    keys: Sequence[int],
    build: Builder,
    *,
    context: FoldContext,
    ranked: bool = False,
) -> ChunkOutcome:
    """Write one chunk of an act: lock, read, build, ``apply``, events. At most :data:`CHUNK` items.

    ``ranked`` says the act can change an item's rank among its photo's items (see
    :func:`lock_scope`); an act that does not say so and turns out to write such a claim still folds
    correctly, because ``apply`` widens its own scope, but it would lock out of order, so a builder
    of ``exclude``, ``restore``, geometry, a drawn item or a withdraw is always called with it.
    """
    requested = sorted(set(keys))
    if len(requested) > CHUNK:
        msg = f'a chunk holds at most {CHUNK} items, got {len(requested)}'
        raise ValueError(msg)
    locked = await lock_scope(session, requested, ranked=ranked)
    seen = await see_items(
        session, project, [k for k in requested if k in set(locked)], context=context
    )
    acts = {key: build(item) for key, item in seen.items()}
    written = sorted(k for k, act in acts.items() if not act.empty)
    missing = tuple(k for k in requested if k not in seen)
    skipped = tuple(k for k in sorted(seen) if k not in set(written))
    if not written:
        return ChunkOutcome(skipped=skipped, missing=missing)
    applied = await apply(
        session,
        project,
        claims=[c for k in written for c in acts[k].claims],
        results=[r for k in written for r in acts[k].results],
        item_keys=written,
        context=context,
    )
    await _announce(
        session,
        project,
        [
            {**classified, 'crop_id': seen[k].view.crop_id}
            for k in written
            if (classified := acts[k].classified)
        ],
    )
    return ChunkOutcome(tuple(written), skipped, missing, applied, len(applied.appended))


async def _announce(
    session: AsyncSession, project: uuid.UUID, payloads: Sequence[Mapping[str, Any]]
) -> None:
    now = time.time()
    await insert_events_async(
        session,
        project,
        [(CROP_CLASSIFIED, {'topic': 'crop', 'ts': now, **p}) for p in payloads],
    )


@dataclass(frozen=True)
class PageOutcome:
    written: tuple[str, ...]
    """Wire ids of the items the act wrote something for."""
    skipped: tuple[str, ...]
    """Wire ids of items that exist and that the act's own rule refused."""
    missing: tuple[str, ...]
    """Wire ids that no longer name an item."""


async def write_page(
    project: uuid.UUID,
    op_id: str,
    build_for: BuilderFor,
    crop_ids: Sequence[str],
    *,
    ranked: bool = False,
) -> PageOutcome:
    """One chunk, one transaction: the wire ids of a page turned into keys, then written."""
    async with async_session_factory()() as session, project_tx(session, project):
        keys = await item_keys_by_crop_id(session, project, crop_ids)
        context = await fold_context(session, project)
        build = await build_for(session, op_id)
        outcome = await write_chunk(
            session, project, list(keys.values()), build, context=context, ranked=ranked
        )
    by_key = {key: crop_id for crop_id, key in keys.items()}
    return PageOutcome(
        tuple(by_key[k] for k in outcome.written),
        tuple(by_key[k] for k in outcome.skipped),
        tuple(c for c in crop_ids if c not in keys),
    )


@dataclass(frozen=True)
class ActResult:
    op_id: uuid.UUID
    written: tuple[str, ...]
    skipped: tuple[str, ...]
    missing: tuple[str, ...]


async def run_act(
    project: uuid.UUID,
    crop_ids: Sequence[str],
    *,
    kind: str,
    created_by: str,
    params: Mapping[str, Any],
    build_for: BuilderFor,
    ranked: bool = False,
) -> ActResult:
    """A person's act on the wire ids ``crop_ids`` as one operation: its row first, its claims in
    chunks (one transaction each), then the row ``written`` with the count. A bulk act that needs
    a job (the label job) writes its chunks itself, between its checkpoints."""
    async with async_session_factory()() as session, project_tx(session, project):
        op_id = await open_operation(
            session, project, kind=kind, created_by=created_by, params=dict(params)
        )
    return await write_act(project, op_id, crop_ids, build_for, params=params, ranked=ranked)


async def write_act(
    project: uuid.UUID,
    op_id: uuid.UUID,
    crop_ids: Sequence[str],
    build_for: BuilderFor,
    *,
    params: Mapping[str, Any],
    ranked: bool = False,
) -> ActResult:
    """The claims of the open operation ``op_id`` on the wire ids ``crop_ids``, in chunks (one
    transaction each), then the row ``written`` with ``params`` and the count. Called again on
    the same operation and ids it appends nothing twice (the claims' unique key holds the
    operation), so an act that stores its ids can resume after a crash."""
    ids = list(dict.fromkeys(crop_ids))
    written: list[str] = []
    skipped: list[str] = []
    missing: list[str] = []
    for chunk in batched(ids, CHUNK):
        page = await write_page(project, str(op_id), build_for, chunk, ranked=ranked)
        written += page.written
        skipped += page.skipped
        missing += page.missing
    async with async_session_factory()() as session, project_tx(session, project):
        await save_label_operation(
            session,
            project,
            op_id,
            status='written',
            params={**params, 'count': len(written), 'finished_at': now_iso()},
        )
    return ActResult(op_id, tuple(written), tuple(skipped), tuple(missing))


class _NothingToWriteError(Exception):
    """The act wrote nothing; the operation row opened for it must not stay."""

    def __init__(self, status: str) -> None:
        super().__init__(status)
        self.status = status


@dataclass(frozen=True)
class OneResult:
    op_id: uuid.UUID | None
    status: str
    """``written``; ``skipped`` (the act's own rule refused the item: no operation is left behind);
    ``missing`` (no such item)."""


async def run_one(
    project: uuid.UUID,
    crop_id: str,
    *,
    kind: str,
    created_by: str,
    params: Mapping[str, Any],
    build_for: BuilderFor,
    ranked: bool = False,
) -> OneResult:
    """A person's act on one item, whole in one transaction: the operation's row, the claims and
    the fold commit together or not at all. An act that can refuse by raising (a stale revision, a
    box that leaves regions outside it) uses this, not :func:`run_act`: the refusal rolls the row
    back, where ``run_act`` would leave an operation that is still ``writing``."""
    try:
        async with async_session_factory()() as session, project_tx(session, project):
            keys = await item_keys_by_crop_id(session, project, [crop_id])
            if not keys:
                raise _NothingToWriteError('missing')
            op_id = await open_operation(
                session, project, kind=kind, created_by=created_by, params=dict(params)
            )
            context = await fold_context(session, project)
            build = await build_for(session, str(op_id))
            outcome = await write_chunk(
                session, project, list(keys.values()), build, context=context, ranked=ranked
            )
            if not outcome.written:
                raise _NothingToWriteError('missing' if outcome.missing else 'skipped')
            await save_label_operation(
                session,
                project,
                op_id,
                status='written',
                params={**params, 'count': 1, 'finished_at': now_iso()},
            )
    except _NothingToWriteError as refused:
        return OneResult(None, refused.status)
    return OneResult(op_id, 'written')


# --- the gallery -----------------------------------------------------------------------------------
#
# Lock order (15a section 7): (1) the operation row, (4) entities, (5) photos, (7) faces, each in
# ascending key order; a chunk never goes back a rank and never locks an item, and ``apply`` (items)
# is never called, so ``RANK_CHANGING_KINDS`` widens nothing here. ``photo_state.revision`` and
# ``entity_state.revision`` count the subject's claims and withdraws, so an ``expected_revision`` is
# compared under the lock with a number a rebuild reproduces. No event is written: no consumer reads
# a library event, and the frontend refreshes from the act's answer.


@dataclass(frozen=True)
class GallerySubjects:
    """The keys a gallery act names; a mixed selection is resolved to photo keys before."""

    photo_keys: tuple[int, ...] = ()
    entity_keys: tuple[int, ...] = ()
    face_keys: tuple[int, ...] = ()
    people: bool = False
    """The act writes people (a name, a merge, a face's person): it takes the project's people lock
    before any row lock, the order the grouping and assignment jobs and the erasure of a person use."""


@dataclass(frozen=True)
class GallerySeen:
    """What a gallery act sees, read under the locks."""

    photos: Mapping[int, int]
    """photo_key -> ``photo_state.revision`` (0 for a photo with no row yet)."""
    entities: Mapping[int, int]
    """entity_key -> ``entity_state.revision`` (0 for an entity with no row yet)."""
    faces: Mapping[int, FaceRef]
    missing: GallerySubjects
    """Requested and no longer there: a bulk act skips them, a one-subject act answers 404."""


type GalleryBuilder = Callable[[GallerySeen], Sequence[ClaimDraft]]
type GalleryBuilderFor = Callable[[AsyncSession, str], Awaitable[GalleryBuilder]]
"""Makes the act's builder in the chunk's transaction, for the operation's id. It runs again in every
chunk and on every resume, so an entity the act creates comes from ``create_entity(..., op_id=,
slot=)``, which answers the same row each time; the builder creates before the locks are taken."""


class RevisionConflictError(Exception):
    """The subject changed since the person saw it: 409 ``revision_conflict``. ``key`` is the
    integer key, for the log only: the route answers with the wire id it was given."""

    def __init__(self, kind: str, key: int, expected: int, actual: int) -> None:
        super().__init__(f'{kind} {key}: expected revision {expected}, found {actual}')
        self.kind = kind
        self.key = key
        self.expected = expected
        self.actual = actual


class KeywordExistsError(Exception):
    """A keyword of that name already exists under that parent: 409 ``keyword_exists``.
    ``entity_id`` is the existing keyword's wire id when the builder found it, ``None`` when a
    racing write was caught by ``uq_entity_state_keyword``. Only :func:`run_gallery_one` maps the
    violation, so a keyword create, rename or move is a one-subject act; the bulk path raises the
    raw ``IntegrityError``."""

    def __init__(self, entity_id: str | None) -> None:
        super().__init__(f'keyword exists: {entity_id}')
        self.entity_id = entity_id


KEYWORD_UNIQUE = 'uq_entity_state_keyword'


@dataclass(frozen=True)
class GalleryChunkOutcome:
    drafted: int = 0
    """Claims the builder made (a replayed chunk makes the same ones and appends none)."""
    appended: int = 0
    missing: GallerySubjects = field(default_factory=GallerySubjects)
    applied: GalleryOutcome | None = None
    """``None`` when the builder made nothing."""
    drafts: tuple[ClaimDraft, ...] = ()
    """The claims handed to the write: the builder's, less what the person changed since."""


@dataclass(frozen=True)
class GalleryActResult:
    op_id: uuid.UUID
    written: int
    """Claims made over every chunk: the operation's ``count``."""
    appended: int
    missing: GallerySubjects


@dataclass(frozen=True)
class GalleryOneResult:
    op_id: uuid.UUID | None
    status: str
    """``written``; ``skipped`` (the builder made nothing); ``missing`` (a subject is gone). No
    operation is left behind unless ``written``."""


@dataclass(frozen=True)
class GalleryUndoTally:
    op_id: uuid.UUID
    withdrawn: int
    """Withdraws appended by this pass (a resumed pass counts only the rest)."""
    cancelled: bool = False
    """The job was cancelled between pages; the operation stays ``undoing``."""
    faces_gone: int = 0
    """Face claims withdrawn whose face row is gone (a detector re-run dropped it): nothing to
    refold for them."""


def _absent(wanted: Iterable[int], held: Iterable[int]) -> tuple[int, ...]:
    kept = set(held)
    return tuple(k for k in sorted(set(wanted)) if k not in kept)


async def lock_gallery(
    session: AsyncSession, project: uuid.UUID, subjects: GallerySubjects
) -> GallerySeen:
    """Lock the subjects in the plan's order, entities (rank 4), photos (5), faces (7), each
    ascending, then read the revisions and face references of what is still there. An act on
    people holds the people lock first: it serialises with a grouping chunk that writes the same
    persons' faces instead of leaving a lock cycle to PostgreSQL."""
    if subjects.people:
        await lock_person_assign(session, current_project_key(), wait=True)
    entities = await lock_entities(session, subjects.entity_keys)
    photos = await lock_photos(session, subjects.photo_keys)
    faces = await lock_faces(session, subjects.face_keys)
    photo_rev = await photo_revisions(session, project, photos)
    entity_rev = await entity_revisions(session, project, entities)
    refs = await face_refs(session, faces)
    missing = GallerySubjects(
        _absent(subjects.photo_keys, photos),
        _absent(subjects.entity_keys, entities),
        _absent(subjects.face_keys, faces),
    )
    return GallerySeen(
        {k: photo_rev.get(k, 0) for k in photos},
        {k: entity_rev.get(k, 0) for k in entities},
        refs,
        missing,
    )


def require_revision(
    seen: GallerySeen,
    *,
    photo_key: int | None = None,
    entity_key: int | None = None,
    expected: int,
) -> None:
    """Refuse with :class:`RevisionConflictError` unless the one named subject's revision, read
    under its lock, is ``expected``."""
    if entity_key is not None and photo_key is None:
        kind, key, revisions = 'entity', entity_key, seen.entities
    elif photo_key is not None and entity_key is None:
        kind, key, revisions = 'photo', photo_key, seen.photos
    else:
        msg = 'a revision is checked on exactly one photo or one entity'
        raise ValueError(msg)
    if key not in revisions:
        msg = f'{kind} {key} is not locked by this act'
        raise ValueError(msg)
    if revisions[key] != expected:
        raise RevisionConflictError(kind, key, expected, revisions[key])


async def _without_later_changes(
    session: AsyncSession, drafts: list[ClaimDraft]
) -> list[ClaimDraft]:
    """A queued act writes nothing over what the person changed after asking for it
    (:mod:`src.domain.later_changes`). Read under the photo locks, so no later change slips in."""
    asked = [d for d in drafts if d.op_id is not None and is_queued_change(d)]
    if not asked:
        return drafts
    photos = sorted({d.subject.photo_key for d in asked if d.subject.photo_key is not None})
    later = await changed_since_asked(session, str(asked[0].op_id), photos, CHANGE_KINDS)
    return without_changed(drafts, later)


async def write_gallery_chunk(
    session: AsyncSession,
    project: uuid.UUID,
    subjects: GallerySubjects,
    build: GalleryBuilder,
) -> GalleryChunkOutcome:
    """One chunk of a gallery act, in the caller's transaction: lock, see, build, ``apply_gallery``.
    At most :data:`CHUNK` photos; a builder that makes nothing writes nothing."""
    if len(set(subjects.photo_keys)) > CHUNK:
        msg = f'a chunk holds at most {CHUNK} photos, got {len(set(subjects.photo_keys))}'
        raise ValueError(msg)
    seen = await lock_gallery(session, project, subjects)
    drafts = await _without_later_changes(session, list(build(seen)))
    if not drafts:
        return GalleryChunkOutcome(missing=seen.missing)
    face_keys = {ref.face_id: key for key, ref in seen.faces.items()}
    applied = await apply_gallery(
        session, project, claims=drafts, scope=gallery_scope(drafts, face_keys=face_keys)
    )
    return GalleryChunkOutcome(
        len(drafts), len(applied.appended), seen.missing, applied, tuple(drafts)
    )


def _merged(a: GallerySubjects, b: GallerySubjects) -> GallerySubjects:
    return GallerySubjects(
        tuple(sorted({*a.photo_keys, *b.photo_keys})),
        tuple(sorted({*a.entity_keys, *b.entity_keys})),
        tuple(sorted({*a.face_keys, *b.face_keys})),
        a.people or b.people,
    )


async def run_gallery_act(
    project: uuid.UUID,
    *,
    kind: str,
    params: Mapping[str, Any],
    photo_keys: Sequence[int],
    entity_keys: Sequence[int] = (),
    build_for: GalleryBuilderFor,
) -> GalleryActResult:
    """A library act on many photos as one operation: its row first, in its own transaction
    (``created_by`` :data:`LIBRARY_WRITER`), then :func:`write_gallery_act`."""
    async with async_session_factory()() as session, project_tx(session, project):
        op_id = await open_operation(
            session, project, kind=kind, created_by=LIBRARY_WRITER, params=dict(params)
        )
    return await write_gallery_act(
        project,
        op_id,
        params=params,
        photo_keys=photo_keys,
        entity_keys=entity_keys,
        build_for=build_for,
    )


async def write_gallery_act(
    project: uuid.UUID,
    op_id: uuid.UUID,
    *,
    params: Mapping[str, Any],
    photo_keys: Sequence[int],
    entity_keys: Sequence[int] = (),
    build_for: GalleryBuilderFor,
) -> GalleryActResult:
    """The claims of the open operation ``op_id``: the photos in ascending order (the order every writer
    locks in), :data:`CHUNK` at a time, one transaction each, the ``entity_keys`` locked in every chunk; then the row ``written`` with the count. A
    kill leaves the operation ``writing``; called again with the same operation and keys it appends
    nothing twice (the claims' unique key holds the operation)."""
    written = appended = 0
    missing = GallerySubjects()
    for page in list(chunked(sorted(set(photo_keys)), 1, cap=CHUNK)) or [[]]:
        async with async_session_factory()() as session, project_tx(session, project):
            if await undo_started(session, project, op_id):
                return GalleryActResult(op_id, written, appended, missing)
            build = await build_for(session, str(op_id))
            subjects = GallerySubjects(tuple(page), tuple(sorted(set(entity_keys))))
            outcome = await write_gallery_chunk(session, project, subjects, build)
        written += outcome.drafted
        appended += outcome.appended
        missing = _merged(missing, outcome.missing)
    async with async_session_factory()() as session, project_tx(session, project):
        if not await undo_started(session, project, op_id):
            await save_label_operation(
                session,
                project,
                op_id,
                status='written',
                params={**params, 'count': written, 'finished_at': now_iso()},
            )
    return GalleryActResult(op_id, written, appended, missing)


def _one_subject(subjects: GallerySubjects) -> dict[str, int]:
    """The subject an ``expected_revision`` is about: the entity when the act names one, else its
    one photo."""
    if len(subjects.entity_keys) == 1:
        return {'entity_key': subjects.entity_keys[0]}
    if not subjects.entity_keys and len(subjects.photo_keys) == 1:
        return {'photo_key': subjects.photo_keys[0]}
    msg = 'an expected revision needs an act on one entity or one photo'
    raise ValueError(msg)


def _keyword_clash(exc: IntegrityError) -> bool:
    return getattr(getattr(exc.orig, 'diag', None), 'constraint_name', None) == KEYWORD_UNIQUE


async def run_gallery_one(
    project: uuid.UUID,
    *,
    kind: str,
    params: Mapping[str, Any],
    subjects: GallerySubjects,
    build_for: GalleryBuilderFor,
    expected_revision: int | None = None,
) -> GalleryOneResult:
    """A library act on one subject, whole in one transaction: the operation's row
    (:data:`LIBRARY_ONE_WRITER`), the locks, the revision check, the claims and the folds commit
    together or not at all. A refusal (a subject gone, :class:`RevisionConflictError`,
    :class:`KeywordExistsError`, or ``uq_entity_state_keyword`` violated by a racing write, raised
    as :class:`KeywordExistsError`) rolls everything back and leaves no operation."""
    try:
        async with async_session_factory()() as session, project_tx(session, project):
            op_id = await open_operation(
                session, project, kind=kind, created_by=LIBRARY_ONE_WRITER, params=dict(params)
            )
            build = await build_for(session, str(op_id))
            seen = await lock_gallery(session, project, subjects)
            if seen.missing != GallerySubjects():
                raise _NothingToWriteError('missing')
            if expected_revision is not None:
                require_revision(seen, **_one_subject(subjects), expected=expected_revision)
            drafts = list(build(seen))
            if not drafts:
                raise _NothingToWriteError('skipped')
            face_keys = {ref.face_id: key for key, ref in seen.faces.items()}
            await apply_gallery(
                session, project, claims=drafts, scope=gallery_scope(drafts, face_keys=face_keys)
            )
            await save_label_operation(
                session,
                project,
                op_id,
                status='written',
                params={**params, 'count': len(drafts), 'finished_at': now_iso()},
            )
    except _NothingToWriteError as refused:
        return GalleryOneResult(None, refused.status)
    except IntegrityError as exc:
        if _keyword_clash(exc):
            raise KeywordExistsError(None) from exc
        raise
    return GalleryOneResult(op_id, 'written')


async def _start_undo(project: uuid.UUID, op_id: uuid.UUID) -> str:
    """Mark the operation ``undoing`` under its row lock; its kind. A rule's run that is still writing takes the
    same lock before each chunk, so it either commits its chunk first (the walk then withdraws it) or reads
    ``undoing`` and stops."""
    async with async_session_factory()() as session, project_tx(session, project):
        await lock_label_operation_status(session, project, op_id)
        row = await get_label_operation(session, project, op_id)
        if row is None:
            msg = f'no label operation {op_id}'
            raise RecordNotFoundError(msg)
        if row.kind not in LIBRARY_OPERATION_KINDS:
            msg = f'{row.kind} is not a library operation: the item undo walk undoes it'
            raise ValueError(msg)
        await save_label_operation(session, project, op_id, status='undoing', params=row.params)
        return str(row.kind)


@dataclass(frozen=True)
class _UndoPage:
    appended: int
    faces_gone: int
    last_claim_id: int


async def _undo_page(project: uuid.UUID, op: str, after: int, *, people: bool) -> _UndoPage | None:
    """Withdraw the next page of the operation's live claims past ``after`` in one transaction;
    ``None`` when none is left. A face claim whose face row is gone is withdrawn and left out of
    the refold. ``people``: the operation is a person's, so the people lock comes first."""
    async with async_session_factory()() as session, project_tx(session, project):
        page = await live_claims_of_operation(session, op, after_claim_id=after, limit=CHUNK)
        if not page:
            return None
        face_ids = sorted({c.face_id for c in page if c.face_id is not None})
        face_keys = await face_keys_by_id(session, project, face_ids) if face_ids else {}
        gone = [
            c for c in page if c.subject_kind == SubjectKind.FACE and c.face_id not in face_keys
        ]
        subjects = GallerySubjects(
            tuple(sorted({c.photo_key for c in page if c.photo_key is not None})),
            tuple(sorted({c.entity_key for c in page if c.entity_key is not None})),
            tuple(sorted(face_keys.values())),
            people,
        )
        await lock_gallery(session, project, subjects)
        drafts = [withdraw_claim(c.claim_id, op_id=op) for c in page]
        refold = [c for c in page if c not in gone]
        applied = await apply_gallery(
            session, project, claims=drafts, scope=gallery_scope((), refold, face_keys=face_keys)
        )
        return _UndoPage(len(applied.appended), len(gone), page[-1].claim_id)


async def undo_gallery_operation(
    project: uuid.UUID,
    op_id: uuid.UUID,
    *,
    ctx: JobContext | None = None,
    total: int | None = None,
) -> GalleryUndoTally:
    """Undo a library operation: withdraw every live claim it made, page by page.

    The operation's row goes ``undoing`` first (rank 1; an unknown operation raises
    ``RecordNotFoundError``, an item operation ``ValueError``). Each page of at most :data:`CHUNK`
    live claims is one transaction: the subjects it names locked in the plan's order, a withdraw
    of each claim under the undone operation's own id (as the item undo writes them), and the
    refold. After the last page the row is ``undone``. A dead or cancelled run resumes: the walk
    finds only the claims no withdraw names yet (each page starts past the last claim id of the one
    before, so no page rescans what is withdrawn), and ``uq_claims_withdraws`` makes a second undo
    append nothing."""
    people = await _start_undo(project, op_id) in PERSON_OPERATION_KINDS
    withdrawn = faces_gone = after = 0
    while True:
        if ctx is not None and ctx.cancelled():
            return GalleryUndoTally(op_id, withdrawn, cancelled=True, faces_gone=faces_gone)
        page = await _undo_page(project, str(op_id), after, people=people)
        if page is None:
            break
        after = page.last_claim_id
        withdrawn += page.appended
        faces_gone += page.faces_gone
        if ctx is not None:
            await ctx.progress(withdrawn, total, 'undoing')
    async with async_session_factory()() as session, project_tx(session, project):
        row = await get_label_operation(session, project, op_id)
        await save_label_operation(
            session,
            project,
            op_id,
            status='undone',
            params={} if row is None else row.params,
            undone_at=datetime.now(UTC),
        )
    return GalleryUndoTally(op_id, withdrawn, faces_gone=faces_gone)
