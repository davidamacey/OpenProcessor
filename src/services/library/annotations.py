"""A person's marks on photos (favourite, pick, archive, hidden) and the engine every such act shares.

An act is a :class:`PhotoAct`: the operation kind it records and how one photo's marks become claims
(only the photos whose marks differ get one, so an undo never reverts a value the act did not set
and a later edit is kept). Up to :data:`INLINE_MAX_PHOTOS` photos run in the request, in one
transaction; more run as job ``library_bulk_op`` in chunks of 1,000 whose cursor is saved in the
chunk's own transaction, so a killed job resumes after the last chunk it wrote. Every claim is
written by ``src.services.record.human.write_gallery_chunk``, the one writer of the gallery's state.
"""

from __future__ import annotations

import uuid
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from src.db.queries.library_filter import filter_rule
from src.db.repos.library_annotations import PhotoMarks, photo_marks
from src.db.repos.photo_locks import lock_photos
from src.db.repos.records import get_label_operation, new_label_operation_id, save_label_operation
from src.db.session import async_session_factory, project_tx
from src.domain import claim_builders_library_photo as builders
from src.domain.library_operations import LOCKED_MOVE
from src.schemas.curation.library_organise import LibraryOpResponse, LibrarySelection
from src.services.accounts import AccountRefusalError
from src.services.jobs.service import start_job
from src.services.library import query
from src.services.library.changes import announce_library_changed
from src.services.record.human import (
    LIBRARY_ONE_WRITER,
    LIBRARY_WRITER,
    GallerySubjects,
    open_operation,
    undo_started,
    write_gallery_chunk,
)
from src.utils.timeutil import now_iso


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.claims import ClaimDraft
    from src.schemas.curation.library_organise import AnnotationSet

INLINE_MAX_PHOTOS = 200
"""Photos an act changes inside the request (the 500 ms budget of the plan); more is a job."""

BULK_JOB_KIND = 'library_bulk_op'

type Plan = Callable[[PhotoMarks, int, str | None], dict[str, ClaimDraft]]
"""One photo's marks to the claims that change it, by the field each changes."""


@dataclass(frozen=True)
class PhotoAct:
    """An operation kind, what it asked (recorded in the operation's ``params['set']``) and its plan."""

    kind: str
    asked: Mapping[str, Any]
    plan: Plan
    moves_lock: bool = False
    """The act moves photos into or out of the locked folder: the only kind that may name a locked photo."""
    reasons: tuple[str, ...] = ()
    """The labels of the culling reasons the person accepted, recorded in the operation's ``params['reasons']`` so
    the operations list can say why ("Rejected 12 photos suggested as blurry")."""
    locked: query.LockedMode = 'with'
    """Which locked photos its selection reaches (:data:`~src.services.library.query.LockedMode`): ``with`` so
    an act on a locked photo is refused by name, ``list`` for a move out, which reads the folder."""


@dataclass
class Tally:
    """What the chunks of an act changed: photos, and photos by field."""

    photos: int = 0
    changes: Counter[str] = field(default_factory=Counter)

    def add(self, planned: Mapping[int, Mapping[str, object]]) -> None:
        for fields in planned.values():
            if fields:
                self.photos += 1
                self.changes.update(fields.keys())


VISIBILITY_MOVES: Final = frozenset({'trashed', 'restored', 'locked', 'archived', 'hidden'})
"""The claim fields that move a photo in or out of the default timeline: a chunk that wrote one announces
``library.changed``."""

_MARKS: dict[str, Callable[..., ClaimDraft]] = {
    'favourite': builders.favourite_set,
    'pick': builders.pick_set,
    'archived': builders.archived_set,
    'hidden': builders.hidden_set,
}


def annotate_act(asked: AnnotationSet) -> PhotoAct:
    """The marks the person set; a field sent as ``null`` is not asked."""
    wanted = {f: v for f in asked.model_fields_set if (v := getattr(asked, f)) is not None}
    if not wanted:
        msg = 'set names at least one field'
        raise ValueError(msg)
    return annotate_of(wanted)


def annotate_of(wanted: Mapping[str, Any]) -> PhotoAct:
    def plan(marks: PhotoMarks, key: int, op_id: str | None) -> dict[str, ClaimDraft]:
        return {
            name: _MARKS[name](key, value=value, op_id=op_id)
            for name, value in wanted.items()
            if getattr(marks, name) != value
        }

    return PhotoAct('annotate', dict(wanted), plan)


def trash_act() -> PhotoAct:
    def plan(marks: PhotoMarks, key: int, op_id: str | None) -> dict[str, ClaimDraft]:
        return (
            {} if marks.trashed_at is not None else {'trashed': builders.trashed(key, op_id=op_id)}
        )

    return PhotoAct('trash', {}, plan)


def restore_act() -> PhotoAct:
    def plan(marks: PhotoMarks, key: int, op_id: str | None) -> dict[str, ClaimDraft]:
        if marks.trashed_at is None:
            return {}
        return {'restored': builders.untrashed(key, op_id=op_id)}

    return PhotoAct('restore', {}, plan)


def lock_act(*, value: bool) -> PhotoAct:
    """Move photos into (``True``) or out of (``False``) the locked folder. A photo already there (or not
    there) and a trashed photo are left alone: a trashed photo is restored before it can be locked."""

    def plan(marks: PhotoMarks, key: int, op_id: str | None) -> dict[str, ClaimDraft]:
        if marks.locked == value or (value and marks.trashed_at is not None):
            return {}
        return {'locked': builders.locked_set(key, value=value, op_id=op_id)}

    return PhotoAct(
        LOCKED_MOVE, {'locked': value}, plan, moves_lock=True, locked='with' if value else 'list'
    )


def refuse_locked(act: PhotoAct, marks: Mapping[int, PhotoMarks]) -> None:
    """409 ``photo_locked`` when ``act`` is not a move into or out of the folder and a photo of its
    selection is locked: a locked photo is changed from inside the folder only, after it is moved out."""
    if not act.moves_lock and any(m.locked for m in marks.values()):
        raise AccountRefusalError(409, 'photo_locked')


def act_of(kind: str, params: Mapping[str, Any]) -> PhotoAct:
    """The act an operation row records (a job rebuilds it from its operation after a kill)."""
    if kind == 'annotate':
        return annotate_of(params['set'])
    if kind == 'trash':
        return trash_act()
    if kind == 'restore':
        return restore_act()
    if kind == LOCKED_MOVE:
        return lock_act(value=bool(params['set']['locked']))
    msg = f'{kind} is not a photo act'
    raise ValueError(msg)


async def selection_scope(
    session: AsyncSession, project: uuid.UUID, selection: LibrarySelection
) -> Any:
    """The scope the resolver reads the selection under: the classes, the people and the smart album its
    filter names, and those its ``rule`` names, resolved (the same reads :func:`timeline.scope_for` makes for a list)."""
    f = selection.filter
    return await query.library_scope(
        session,
        project,
        class_names=[] if f is None else f.class_name or [],
        smart_albums=() if f is None or f.smart_album is None else (f.smart_album,),
        rules=() if f is None or f.rule is None else (filter_rule(f.rule),),
        persons=() if f is None else query.persons_of(f),
        points=() if f is None else query.points_of(f),
        typed_text=None if f is None else query.typed_text_of(f),
        reading_check=f is not None and bool(f.plate_text_to_check),
        expressions=f is not None and query.expressions_of(f),
    )


async def first_chunk(
    session: AsyncSession,
    project: uuid.UUID,
    selection: LibrarySelection,
    *,
    watermark: int | None,
    after: str | None,
    locked: query.LockedMode = 'out',
) -> query.SelectionChunk:
    """The next chunk of the selection after ``after``; the walk is not held open between chunks."""
    scope = await selection_scope(session, project, selection)
    async for chunk in query.resolve_selection(
        session, scope, selection, watermark=watermark, after=after, locked=locked
    ):
        return chunk
    return query.SelectionChunk((), None)


async def write_photo_chunk(
    session: AsyncSession, project: uuid.UUID, act: PhotoAct, keys: list[int], op_id: uuid.UUID
) -> Tally:
    """One chunk of an act in the caller's transaction: the photos locked, their marks read under
    the lock, the claims of the photos that differ written by the gallery's chunk writer."""
    locked = await lock_photos(session, keys)
    marks = await photo_marks(session, project, locked)
    refuse_locked(act, marks)
    planned = {k: act.plan(marks.get(k, PhotoMarks()), k, str(op_id)) for k in locked}
    drafts = [d for k in sorted(planned) for d in planned[k].values()]
    outcome = await write_gallery_chunk(
        session, project, GallerySubjects(tuple(locked)), lambda _seen: drafts
    )
    # a queued act leaves what the person changed since; the tally names only what it wrote
    written = {(d.subject.photo_key, d.kind) for d in outcome.drafts}
    tally = Tally()
    tally.add(
        {k: {f: d for f, d in of.items() if (k, d.kind) in written} for k, of in planned.items()}
    )
    if VISIBILITY_MOVES & tally.changes.keys():
        await announce_library_changed(session, project)
    return tally


async def dry_run(
    session: AsyncSession, project: uuid.UUID, act: PhotoAct, selection: LibrarySelection
) -> LibraryOpResponse:
    """What the act would change: the selection walked chunk by chunk, each chunk's marks read in
    one statement; nothing is written."""
    tally = Tally()
    after: str | None = None
    while True:
        chunk = await first_chunk(
            session, project, selection, watermark=None, after=after, locked=act.locked
        )
        marks = await photo_marks(session, project, chunk.photo_keys)
        refuse_locked(act, marks)
        tally.add({k: act.plan(marks.get(k, PhotoMarks()), k, None) for k in chunk.photo_keys})
        if chunk.after is None:
            break
        after = chunk.after
    return LibraryOpResponse(
        dry_run=True, n_photos=tally.photos, changes=dict(tally.changes), op_id=None, job_id=None
    )


class _NothingToChangeError(Exception):
    """Every photo already has the asked marks: no operation is left behind."""


def _params(act: PhotoAct, selection: LibrarySelection, **more: Any) -> dict[str, Any]:
    return {
        'set': dict(act.asked),
        'selection': selection.model_dump(mode='json', exclude_none=True),
        'n_photos': 0,
        'changes': {},
        **({'reasons': list(act.reasons)} if act.reasons else {}),
        **more,
    }


async def _run_inline(
    session: AsyncSession,
    project: uuid.UUID,
    act: PhotoAct,
    selection: LibrarySelection,
    keys: list[int],
) -> LibraryOpResponse:
    writer = LIBRARY_ONE_WRITER if len(keys) == 1 else LIBRARY_WRITER
    params = _params(act, selection)
    op_id = await open_operation(session, project, kind=act.kind, created_by=writer, params=params)
    tally = await write_photo_chunk(session, project, act, keys, op_id)
    if tally.photos == 0:
        raise _NothingToChangeError
    done = {**params, 'n_photos': tally.photos, 'changes': dict(tally.changes)}
    await save_label_operation(
        session, project, op_id, status='written', params={**done, 'finished_at': now_iso()}
    )
    return LibraryOpResponse(
        dry_run=False,
        n_photos=tally.photos,
        changes=dict(tally.changes),
        op_id=str(op_id),
        job_id=None,
    )


async def _start_bulk(
    project: uuid.UUID,
    act: PhotoAct,
    selection: LibrarySelection,
    *,
    selected: int,
    watermark: int | None,
) -> LibraryOpResponse:
    """Open the operation and start job ``library_bulk_op`` in one transaction."""
    async with async_session_factory()() as session, project_tx(session, project):
        op_id = await new_label_operation_id(session)
    params = _params(act, selection, selected=selected, watermark=watermark, cursor=None)

    async def open_row(inner: AsyncSession, job: Any) -> None:
        await open_operation(
            inner,
            project,
            kind=act.kind,
            created_by=LIBRARY_WRITER,
            params=params,
            op_id=op_id,
            job_id=job.id,
        )

    async with async_session_factory()() as session:
        started = await start_job(
            session,
            BULK_JOB_KIND,
            project,
            params={'op_id': str(op_id), 'action': 'act'},
            requested_by='api',
            with_rows=open_row,
        )
    return LibraryOpResponse(
        dry_run=False,
        n_photos=selected,
        changes={},
        op_id=str(op_id),
        job_id=str(started.job.id),
    )


async def run_photo_act(
    project: uuid.UUID, act: PhotoAct, selection: LibrarySelection, *, dry: bool
) -> LibraryOpResponse:
    """One request is one operation: a dry run, an inline act of at most :data:`INLINE_MAX_PHOTOS`
    photos, or a job. A selection whose photos already have the asked marks changes nothing and
    records no operation.

    Raises:
        FilterNotMovedError: the filter sets a pending field (400).
        CursorError: never from a request's own selection.
        ValueError: a malformed filter value or bucket (400).
    """
    async with async_session_factory()() as session, project_tx(session, project):
        if dry:
            return await dry_run(session, project, act, selection)
        scope = await selection_scope(session, project, selection)
        total = await query.count_selection(
            session, scope, selection, cap=INLINE_MAX_PHOTOS, locked=act.locked
        )
        if not total.capped:
            keys = [
                k
                async for chunk in query.resolve_selection(
                    session, scope, selection, locked=act.locked
                )
                for k in chunk.photo_keys
            ]
            try:
                return await _run_inline(session, project, act, selection, keys)
            except _NothingToChangeError:
                return LibraryOpResponse(
                    dry_run=False, n_photos=0, changes={}, op_id=None, job_id=None
                )
        selected = (await query.count_selection(session, scope, selection, locked=act.locked)).n
        watermark = await query.selection_watermark(session, project)
    return await _start_bulk(project, act, selection, selected=selected, watermark=watermark)


@dataclass(frozen=True)
class BulkOutcome:
    n_photos: int
    changes: dict[str, int]
    complete: bool


async def continue_bulk_op(
    project: uuid.UUID,
    op_id: uuid.UUID,
    *,
    cancelled: Callable[[], bool],
    progress: Callable[[int, int, str], Awaitable[None]] | None = None,
) -> BulkOutcome:
    """Walk the operation's selection from its saved cursor, one chunk per transaction, saving the
    cursor and the running totals with the chunk's claims; a replayed chunk appends nothing twice.
    At the end the operation is ``written``. A cancelled run leaves it ``writing``; a run whose
    operation a person has since undone writes nothing more. ``progress`` is told the photos walked of
    the photos selected, after each chunk."""
    async with async_session_factory()() as session, project_tx(session, project):
        row = await get_label_operation(session, project, op_id)
    if row is None:
        msg = f'no label operation {op_id}'
        raise LookupError(msg)
    params = dict(row.params)
    if row.status == 'written':
        return BulkOutcome(int(params['n_photos']), dict(params['changes']), complete=True)
    act = act_of(row.kind, params)
    selection = LibrarySelection.model_validate(params['selection'])
    changes: Counter[str] = Counter(params['changes'])
    n_photos = int(params['n_photos'])
    walked = int(params.get('walked', 0))
    after: str | None = params.get('cursor')
    while not cancelled():
        async with async_session_factory()() as session, project_tx(session, project):
            chunk = await first_chunk(
                session,
                project,
                selection,
                watermark=params['watermark'],
                after=after,
                locked=act.locked,
            )
        async with async_session_factory()() as session, project_tx(session, project):
            if await undo_started(session, project, op_id):
                break
            tally = await write_photo_chunk(session, project, act, list(chunk.photo_keys), op_id)
            walked += len(chunk.photo_keys)
            n_photos += tally.photos
            changes.update(tally.changes)
            params = {
                **params,
                'cursor': chunk.after,
                'walked': walked,
                'n_photos': n_photos,
                'changes': dict(changes),
            }
            finished = chunk.after is None
            if finished:
                params['finished_at'] = now_iso()
            await save_label_operation(
                session, project, op_id, status='written' if finished else 'writing', params=params
            )
        if progress is not None:
            await progress(walked, int(params['selected']), 'changing')
        if finished:
            return BulkOutcome(n_photos, dict(changes), complete=True)
        after = chunk.after
    return BulkOutcome(n_photos, dict(changes), complete=False)
