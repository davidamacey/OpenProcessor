"""Undo a label operation: withdraw, per item, every live claim the operation made.

One transaction per chunk of at most :data:`~src.services.record.human.CHUNK` items inserts the
withdraws and folds the items, so the stored state always equals the fold of the live claims; a
dead job resumes where the claim log says (the claims no withdraw names yet) and an item undone
twice is a no-op (15a section 3.5). The outcome of each item (:class:`~src.domain.label_ops.UndoOutcome`)
is decided from its own claims in the chunk, under the item lock, so a person's write that races
the undo is counted, never lost. An operation of opinion rows (adoption, propagation) has no
claims: its rows are deleted and the items folded.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from src.config.project_context import current_project_id
from src.core.logging import get_logger
from src.db.repos.claims import live_claims_of_operation
from src.db.repos.fold_load import load_registry
from src.db.repos.items import lock_items
from src.db.repos.records import delete_operation_opinions, opinion_keys_of_operation
from src.db.session import async_session_factory, project_tx
from src.domain.claim_builders import LiveOperation, withdraw_operation
from src.domain.fold import fold_item
from src.domain.label_ops import UndoOutcome, live_claims_of, opinion_undo_outcome, undo_outcome
from src.services.curation.label_ops.store import (
    UNDO_PASSES_KEPT,
    LabelOpRecord,
    ServedStatus,
    parse_op_id,
    read_op,
    save_op,
    served_status,
)
from src.services.jobs.service import start_job
from src.services.record.apply import apply
from src.services.record.context import fold_context
from src.services.record.human import CHUNK, Act, see_items, write_chunk
from src.services.rejections import rejection
from src.utils.timeutil import now_iso


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.jobs import JobRow
    from src.domain.results import RegistrySnapshot
    from src.services.record.apply import FoldContext
    from src.services.record.human import Seen
    from src.tasks.runtime.context import JobContext

logger = get_logger(__name__)

KIND = 'label_undo'

OPINION_KINDS = frozenset({'adopt_detector', 'assist_loop_propagate'})
"""Operations whose writes are machine opinion rows, not claims."""

PASS_KEYS = tuple(o.value for o in UndoOutcome)


def _outcome_of(
    seen: Seen, op_id: str, registry: RegistrySnapshot, context: FoldContext
) -> UndoOutcome:
    """What an undo of ``op_id`` does for one item: the rule of the claims, plus the fold of the
    item without the operation's claims (a class renamed away or deleted since does not resolve)."""
    claims = seen.inputs.claims
    without = replace(seen.inputs, claims=tuple(c for c in claims if c.op_id != op_id))
    refold = fold_item(without, registry, context.settings)
    unresolved = refold is not None and refold.state.class_unresolved
    return undo_outcome(claims, op_id, unresolved_without=unresolved)


async def _claim_chunk(
    session: AsyncSession,
    project: uuid.UUID,
    op_id: str,
    keys: Sequence[int],
    *,
    context: FoldContext,
    dry_run: bool,
) -> Counter[str]:
    registry = await load_registry(session, project)
    tally: Counter[str] = Counter()

    def build(seen: Seen) -> Act:
        outcome = _outcome_of(seen, op_id, registry, context)
        tally[outcome.value] += 1
        live = live_claims_of(seen.inputs.claims, op_id)
        if not live:
            return Act()
        operation = LiveOperation(op_id, '', tuple(c.claim_id for c in live))
        return Act(claims=withdraw_operation(seen.view, operation, op_id=op_id))

    if dry_run:
        for seen in (await see_items(session, project, keys, context=context)).values():
            build(seen)
    else:
        await write_chunk(session, project, keys, build, context=context, ranked=True)
    return tally


async def _opinion_chunk(
    session: AsyncSession,
    project: uuid.UUID,
    op_id: str,
    keys: Sequence[int],
    *,
    context: FoldContext,
    dry_run: bool,
) -> Counter[str]:
    held = list(keys) if dry_run else await lock_items(session, keys)
    seen = await see_items(session, project, held, context=context)
    if dry_run:
        counted = held
    else:
        counted = await delete_operation_opinions(session, parse_op_id(op_id), held)
        await apply(session, project, item_keys=counted, context=context)
    return Counter(
        opinion_undo_outcome(seen[key].inputs.claims).value
        if key in seen
        else UndoOutcome.RESTORED.value
        for key in counted
    )


async def _walk(
    record: LabelOpRecord, *, dry_run: bool, ctx: JobContext | None = None
) -> Counter[str] | None:
    """The outcomes of every item of the operation; ``None`` when ``ctx`` was cancelled."""
    project = current_project_id()
    op_key = parse_op_id(record.op_id)
    opinions = record.kind in OPINION_KINDS
    tally: Counter[str] = Counter()
    after = 0
    previous: set[int] = set()
    while True:
        if ctx is not None and ctx.cancelled():
            return None
        async with async_session_factory()() as session, project_tx(session, project):
            if opinions:
                keys = await opinion_keys_of_operation(session, op_key, after=after, limit=CHUNK)
                after = keys[-1] if keys else after
            else:
                page = await live_claims_of_operation(
                    session, record.op_id, after_claim_id=after, limit=CHUNK
                )
                after = page[-1].claim_id if page else after
                found = {c.item_key for c in page if c.item_key is not None}
                keys = sorted(found - previous)
                previous = found
            if not keys and (opinions or not page):
                return tally
            if keys:
                context = await fold_context(session, project)
                chunk = _opinion_chunk if opinions else _claim_chunk
                tally += await chunk(
                    session, project, record.op_id, keys, context=context, dry_run=dry_run
                )
        if ctx is not None:
            await ctx.progress(sum(tally.values()), None, 'undoing')


def _response(
    record: LabelOpRecord, tally: Counter[str], *, dry_run: bool, status: ServedStatus
) -> dict[str, Any]:
    walked = sum(tally.values())
    already = tally[UndoOutcome.ALREADY_UNDONE.value] + max(0, (record.count or 0) - walked)
    counts = {key: tally[key] for key in PASS_KEYS}
    counts[UndoOutcome.ALREADY_UNDONE.value] = already
    return {
        'op_id': record.op_id,
        'dry_run': dry_run,
        'status': status,
        'matched': sum(counts.values()),
        **counts,
    }


def _refuse_if_undone(record: LabelOpRecord) -> None:
    """``409 already_undone``: an undo pass finished; every claim of the operation is withdrawn."""
    if record.status == 'undone':
        raise rejection(409, 'already_undone', f'{record.op_id} was already undone')


async def undo_dry_run(op_id: str) -> dict[str, Any]:
    """The :class:`LabelOpUndoResponse` of a dry pass: counts, nothing written."""
    record = await read_op(op_id)
    _refuse_if_undone(record)
    tally = await _walk(record, dry_run=True)
    assert tally is not None
    return _response(record, tally, dry_run=True, status=await served_status(record))


async def start(session: AsyncSession, project: uuid.UUID, op_id: str) -> JobRow:
    """Queue an undo pass: 404 for an unknown op, 409 ``label_op_in_progress`` while its writer
    runs, ``already_undone`` when it was, 409 ``job_busy`` while another undo runs."""
    record = await read_op(op_id)
    if await served_status(record) == 'writing':
        raise rejection(409, 'label_op_in_progress', f'{op_id} is still being written')
    _refuse_if_undone(record)
    started = await start_job(session, KIND, project, params={'op_id': op_id}, requested_by='api')
    return started.job


async def restore_op(op_id: str, *, ctx: JobContext | None = None) -> dict[str, Any] | None:
    """Run an undo pass over the operation in this process: the :class:`LabelOpUndoResponse`, or
    ``None`` when ``ctx`` (the queued undo's job) was cancelled between chunks. A rerun after any
    failure withdraws exactly the remainder."""
    record = await read_op(op_id)  # fresh: a pass that just finished changed it
    _refuse_if_undone(record)
    record.status = 'undoing'
    await save_op(record)
    tally = await _walk(record, dry_run=False, ctx=ctx)
    if tally is None:
        return None
    response = _response(record, tally, dry_run=False, status='undone')
    record.status = 'undone'
    record.undo_passes = [
        *record.undo_passes,
        {'at': now_iso(), **{k: response[k] for k in PASS_KEYS}},
    ][-UNDO_PASSES_KEPT:]
    await save_op(record)
    logger.info('label_op_undone', op_id=op_id, **{k: response[k] for k in PASS_KEYS})
    return response


async def run_undo(ctx: JobContext) -> dict[str, Any]:
    """Execute the queued undo pass."""
    op_id = ctx.params['op_id']
    response = await restore_op(op_id, ctx=ctx)
    return {'op_id': op_id, 'cancelled': True} if response is None else response
