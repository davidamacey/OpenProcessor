"""The library's operations: the list, the undo of any of them, and the job that finishes a large act.

``label_operations`` holds the library's and labelling's operations side by side; the list serves the
library kinds only, newest first. One left ``writing`` by a job or a request that died is served as
``interrupted`` and can be undone. The undo is the gallery's own walk
(``src.services.record.human.undo_gallery_operation``): it withdraws the operation's live claims, so
a later claim on the same photo is kept. Up to :data:`INLINE_UNDO_MAX` photos undo in the request,
more through job ``library_bulk_op`` (action ``undo``).
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import TYPE_CHECKING, Any

from src.db.repos import jobs as jobs_repo
from src.db.repos.library_operations import (
    OperationListRow,
    count_library_operations,
    list_library_operations,
    operation_photo_keys,
)
from src.db.repos.records import RecordNotFoundError, get_label_operation, save_label_operation
from src.db.session import async_session_factory, current_actor, project_tx
from src.domain import job_states as js, people_words
from src.domain.automation_words import undo_sentence as automation_undo_sentence
from src.domain.library_filter import LibraryFilterSpec
from src.domain.library_operations import (
    AUTOMATION_RUN,
    CAMERA_CLOCK,
    EXCLUSION_RULE_DELETE,
    FACE_DRAW,
    KIND_LABELS,
    LIBRARY_IMPORT,
    LIBRARY_OPERATION_KINDS,
    LISTED_OPERATION_KINDS,
    MEDIA_OPERATION_KINDS,
    OPERATION_SENTENCES,
    QUARANTINE_RESTORE,
    SMART_ALBUM_TAKE_OUT,
    STATE_LABELS,
    UNDO_NOTE,
    photo_count,
)
from src.domain.wire_ids import parse_dashed
from src.schemas.curation.accounts import LabelledChoice
from src.schemas.curation.library_metadata import (
    LibraryOperations,
    MetadataOpResponse,
    OperationDetail,
    OperationRow,
)
from src.services.curation.list_cursor import CursorError, decode_cursor, encode_cursor
from src.services.jobs.bound import bound_job_project
from src.services.jobs.service import start_job
from src.services.library import (
    annotations as photo_acts,
    camera_clocks,
    cleanup_merge,
    exclusions,
    imports,
    media_trash,
    query,
    stacks,
)
from src.services.library.annotations import BULK_JOB_KIND, INLINE_MAX_PHOTOS
from src.services.library.calendar import albums as calendar_albums
from src.services.library.people import faces_drawn
from src.services.library.tiles import keyed_tiles_for
from src.services.record.human import undo_gallery_operation
from src.utils.timeutil import now_iso


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.records import LabelOperationRow
    from src.tasks.runtime.context import JobContext

INLINE_UNDO_MAX = INLINE_MAX_PHOTOS
ABANDONED_AFTER = dt.timedelta(seconds=cleanup_merge.INLINE_DEADLINE_S + 60)
"""How long a request may leave its own operation ``writing`` before it is taken to have died: past the
deadline of the longest inline walk. A writer that is slower than this can still be undone safely, because
it writes nothing more once the undo begins (:func:`~src.services.record.human.undo_started`)."""
_SORT_ID = 'library_operations'
_PHOTOS_SORT = 'library_operation_photos:'


def is_stack_edit(params: Any) -> bool:
    """A stack edit undone by the stack's own walk, not by the photo claim walk: a make or a break
    wrote pair claims and changed the groups of the duplicate run (neither is a photo claim). A pick
    (step ``top``) wrote photo claims only and is undone by the claim walk."""
    return isinstance(params, dict) and params.get('step') in ('make', 'unstack')


class OperationNotFoundError(Exception):
    """No library operation of this project has that id (404)."""


class OperationBusyError(Exception):
    """The operation is still being written or undone (409)."""


class NotAPersonError(ValueError):
    """``mine`` was asked by a caller that is no signed-in person (400): there is no author to match."""


def _cursor_point(cursor: str) -> tuple[dt.datetime, uuid.UUID]:
    values = decode_cursor(cursor, sort_id=_SORT_ID)
    try:
        stamp, key = dt.datetime.fromisoformat(values[0]), parse_dashed(values[1])
    except (IndexError, TypeError, ValueError) as exc:
        msg = 'cursor is not one the operations list served'
        raise CursorError(msg) from exc
    if key is None:
        msg = 'cursor is not one the operations list served'
        raise CursorError(msg)
    return stamp, key


def abandoned(row: LabelOperationRow | OperationListRow, now: dt.datetime) -> bool:
    """A request's own act whose writer died: no job, still ``writing``, past :data:`ABANDONED_AFTER`."""
    return row.status == 'writing' and row.job_id is None and now - row.created_at > ABANDONED_AFTER


async def close_abandoned(project: uuid.UUID, row: LabelOperationRow) -> None:
    """Close an :func:`abandoned` operation; its count died with its writer, so it says so."""
    async with async_session_factory()() as session, project_tx(session, project):
        await save_label_operation(
            session,
            project,
            row.id,
            status='written',
            params={**row.params, 'abandoned': True, 'finished_at': now_iso()},
        )


def _state(
    row: LabelOperationRow | OperationListRow, job_status: str | None, now: dt.datetime
) -> str | None:
    """``writing`` or ``interrupted`` for an operation that is not finished, else ``None``.

    The pattern of :func:`~src.services.curation.label_ops.store.served_status`: the row says it is
    being written and no writer owns the work. A paused or resumable job still owns it (it writes on),
    so only a finished one lets go. With no job a request wrote it itself, or retention pruned the job
    of a finished act: either is let go by its age (:func:`abandoned`).
    """
    if row.status != 'writing':
        return None
    if row.job_id is None:
        dead = abandoned(row, now)
    else:
        dead = job_status is None or job_status in js.TERMINAL
    return 'interrupted' if dead else 'writing'


async def _job_status(session: AsyncSession, job_id: uuid.UUID | None) -> str | None:
    if job_id is None:
        return None
    job = await session.run_sync(lambda sync: jobs_repo.get(sync, job_id))
    return None if job is None else job.status


def _row_fields(
    row: LabelOperationRow | OperationListRow, job_status: str | None
) -> dict[str, Any]:
    state = _state(row, job_status, dt.datetime.now(dt.UTC))
    return {
        'op_id': str(row.id),
        'kind': row.kind,
        'label': OPERATION_SENTENCES[row.kind](row.params),
        'created_at': row.created_at.isoformat(),
        'n_media': photo_count(row.params),
        'undone': row.undone_at is not None,
        'state': state,
        'state_label': None if state is None else STATE_LABELS[state],
    }


def _caller_key() -> int:
    actor = current_actor()
    if actor is None or actor.user_key is None:
        msg = 'mine needs a signed-in person'
        raise NotAPersonError(msg)
    return actor.user_key


async def list_operations(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    cursor: str | None,
    limit: int,
    kinds: Sequence[str] | None = None,
    mine: bool = False,
) -> LibraryOperations:
    """One page of the library's operations, narrowed to ``kinds`` and, with ``mine``, to the
    caller's; ``total`` is exact for that narrowing (the retention caps bound it).

    Raises:
        CursorError: the cursor is garbage or belongs to another list (400).
        NotAPersonError: ``mine`` from a caller that is no signed-in person (400).
    """
    after = None if cursor is None else _cursor_point(cursor)
    user_key = _caller_key() if mine else None
    async with project_tx(session, project):
        rows = await list_library_operations(
            session, project, after=after, limit=limit + 1, kinds=kinds, user_key=user_key
        )
        total = await count_library_operations(session, project, kinds=kinds, user_key=user_key)
    page = rows[:limit]
    last = page[-1] if len(rows) > limit else None
    return LibraryOperations(
        operations=[OperationRow(**_row_fields(r, r.job_status)) for r in page],
        next_cursor=(
            None
            if last is None
            else encode_cursor(_SORT_ID, [last.created_at.isoformat(), str(last.id)])
        ),
        total=total,
        undo_note=UNDO_NOTE,
        kind_options=[
            LabelledChoice(value=k, label=KIND_LABELS[k]) for k in LISTED_OPERATION_KINDS
        ],
    )


def _photos_after(cursor: str | None, sort_id: str) -> int:
    if cursor is None:
        return 0
    values = decode_cursor(cursor, sort_id=sort_id)
    if len(values) != 1 or not isinstance(values[0], int) or isinstance(values[0], bool):
        msg = 'cursor is not one the operation detail served'
        raise CursorError(msg)
    return values[0]


async def operation_detail(
    session: AsyncSession, project: uuid.UUID, op_id: str, *, cursor: str | None, limit: int
) -> OperationDetail:
    """One listed operation of the project with a page of the photos it touched, by photo key.

    The photos are the subjects of the operation's claims (the walk of
    :func:`~src.services.record.human.undo_gallery_operation`), so an undone operation still names
    them. Only tiles are served: no face, score or position beyond the tile's own badges. The photos
    pass the library's list rules (``query.build``): a hide rule or the locked folder leaves a photo
    out, a trashed photo stays in.

    Raises:
        OperationNotFoundError: no such listed operation of this project (404).
        CursorError: the cursor is garbage or belongs to another operation (400).
    """
    key = parse_dashed(op_id)
    if key is None:
        raise OperationNotFoundError(op_id)
    sort_id = f'{_PHOTOS_SORT}{key}'
    after = _photos_after(cursor, sort_id)
    async with project_tx(session, project):
        scope = await query.library_scope(session, project)
        # the list rules of every photo list: the project, the hide rules and the locked folder. An operation's
        # photos may be trashed, hidden or archived by it, so the views are not applied; a locked photo is
        # never listed here, whoever asks.
        view = query.build(scope, query.ListSpec(LibraryFilterSpec(visibility='unlocked')))
        row = await get_label_operation(session, project, key)
        if row is None or row.kind not in LISTED_OPERATION_KINDS:
            raise OperationNotFoundError(op_id)
        keys = await operation_photo_keys(
            session, key, after=after, limit=limit + 1, view=view.where, view_params=view.params
        )
        page = keys[:limit]
        tiles = await keyed_tiles_for(session, scope, page)
        job_status = await _job_status(session, row.job_id)
    return OperationDetail(
        **_row_fields(row, job_status),
        photos=[tile for _photo, tile in tiles],
        next_cursor=encode_cursor(sort_id, [page[-1]]) if len(keys) > limit else None,
    )


async def _operation(project: uuid.UUID, op_id: str) -> LabelOperationRow:
    key = parse_dashed(op_id)
    if key is None:
        raise OperationNotFoundError(op_id)
    async with async_session_factory()() as session, project_tx(session, project):
        row = await get_label_operation(session, project, key)
    if row is None or row.kind not in LIBRARY_OPERATION_KINDS:
        raise OperationNotFoundError(op_id)
    return row


async def _undo_by_kind(project: uuid.UUID, key: Any, kind: str, params: Any) -> int | None:
    """The photos an operation kind with its own undo puts back, or ``None`` for the gallery walk.

    A quarantine restore is a record only: its undo changes nothing.
    """
    if kind == QUARANTINE_RESTORE:
        return 0
    if kind in MEDIA_OPERATION_KINDS:
        async with async_session_factory()() as session:
            return await media_trash.undo_media_operation(session, project, key, kind, params)
    if kind == CAMERA_CLOCK:
        async with async_session_factory()() as session:
            return await camera_clocks.undo_clock(session, project, key, params)
    if kind == EXCLUSION_RULE_DELETE:
        async with async_session_factory()() as session:
            return await exclusions.undo_rule_delete(session, project, key, params)
    if kind == SMART_ALBUM_TAKE_OUT:
        async with async_session_factory()() as session:
            return await calendar_albums.undo_take_out(session, project, key, params)
    if kind == 'stack_edit' and is_stack_edit(params):
        async with async_session_factory()() as session:
            return await stacks.undo_edit(session, project, key, params)
    return None


async def _undo_as_job(
    project: uuid.UUID, key: uuid.UUID, n_media: int, op_id: str
) -> MetadataOpResponse:
    async with async_session_factory()() as session:
        started = await start_job(
            session,
            BULK_JOB_KIND,
            project,
            params={'op_id': str(key), 'action': 'undo'},
            requested_by='api',
        )
    return MetadataOpResponse(
        dry_run=False, n_media=n_media, samples=[], op_id=op_id, job_id=str(started.job.id)
    )


async def undo_operation(project: uuid.UUID, op_id: str) -> MetadataOpResponse:
    """Undo one library operation. An operation already undone answers ``n_media = 0``.

    Raises:
        OperationNotFoundError: no such library operation of this project (404).
        OperationBusyError: its job is still writing it (409).
    """
    row = await _operation(project, op_id)
    key = row.id
    if row.status == 'undone':
        return MetadataOpResponse(dry_run=False, n_media=0, samples=[], op_id=op_id, job_id=None)
    if abandoned(row, dt.datetime.now(dt.UTC)):
        # its size died with the request that wrote it, so its undo runs as the job
        await close_abandoned(project, row)
        return await _undo_as_job(project, key, photo_count(row.params), op_id)
    if row.status == 'writing':
        async with async_session_factory()() as session, project_tx(session, project):
            state = _state(row, await _job_status(session, row.job_id), dt.datetime.now(dt.UTC))
        if state != 'interrupted':
            raise OperationBusyError(op_id)
        # how much it wrote may not be recorded, so its undo runs as the job
        return await _undo_as_job(project, key, photo_count(row.params), op_id)
    special = await _undo_by_kind(project, key, row.kind, row.params)
    if special is not None:
        return MetadataOpResponse(
            dry_run=False, n_media=special, samples=[], op_id=op_id, job_id=None
        )
    if row.kind == FACE_DRAW:
        n = await faces_drawn.undo_draw(project, key, row.params)
        return MetadataOpResponse(
            dry_run=False,
            n_media=n,
            samples=[],
            op_id=op_id,
            job_id=None,
            sentence=people_words.face_removed(),
        )
    if photo_count(row.params) > INLINE_UNDO_MAX:
        return await _undo_as_job(project, key, photo_count(row.params), op_id)
    sentence = await _undo_sentence(project, key, row.kind)
    await _forget_import(project, key, row.kind)
    try:
        tally = await undo_gallery_operation(project, key)
    except RecordNotFoundError as exc:
        raise OperationNotFoundError(op_id) from exc
    return MetadataOpResponse(
        dry_run=False,
        n_media=tally.withdrawn,
        samples=[],
        op_id=op_id,
        job_id=None,
        sentence=sentence,
    )


async def _forget_import(project: uuid.UUID, key: uuid.UUID, kind: str) -> None:
    """An import batch is undone in two steps: what it remembered goes first (see :func:`imports.forget_batch`),
    then the gallery walk withdraws its claims."""
    if kind == LIBRARY_IMPORT:
        await imports.forget_batch(project, key)


async def _undo_sentence(project: uuid.UUID, key: uuid.UUID, kind: str) -> str | None:
    """The words of an undo that has something to say: the clean-up merge names the stacks a person changed
    since (read before the walk; the walk withdraws only the merge's claims, so those changes stay)."""
    if kind == cleanup_merge.MERGE_KIND:
        return await cleanup_merge.changed_after_sentence(project, key)
    if kind == AUTOMATION_RUN:
        return automation_undo_sentence((await _operation(project, str(key))).params)
    return None


def _claims_written(params: Mapping[str, Any]) -> int | None:
    """The claims an operation recorded that it wrote (what its undo withdraws), or ``None``."""
    changes = params.get('changes')
    if changes:
        return int(sum(changes.values()))
    count = params.get('count')
    return count if isinstance(count, int) else None


async def run_bulk_job(ctx: JobContext) -> dict[str, Any]:
    """The body of job ``library_bulk_op``: finish a large act from its saved cursor, or undo a
    large operation. A killed job leaves the operation as it was and the resumed job continues."""
    project = ctx.project_id
    if project is None:
        msg = 'job library_bulk_op needs its project'
        raise ValueError(msg)
    key = uuid.UUID(str(ctx.params['op_id']))
    async with bound_job_project(ctx):
        if ctx.params['action'] == 'undo':
            row = await _operation(project, str(key))
            sentence = await _undo_sentence(project, key, row.kind)
            await _forget_import(project, key, row.kind)
            tally = await undo_gallery_operation(
                project, key, ctx=ctx, total=_claims_written(row.params)
            )
            return {
                'n_photos': tally.withdrawn,
                'complete': not tally.cancelled,
                'sentence': sentence,
            }
        outcome = await photo_acts.continue_bulk_op(
            project, key, cancelled=ctx.cancelled, progress=ctx.progress
        )
        return {
            'n_photos': outcome.n_photos,
            'changes': outcome.changes,
            'complete': outcome.complete,
        }
