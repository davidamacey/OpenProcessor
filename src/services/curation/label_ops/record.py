"""Write a bulk label, move, accept or adoption as a recorded operation, on the job queue.

The start route queues a ``label_op`` job; in the same transaction it writes the operation's
record (status ``writing``, owned by the job) and the target ids into ``job_items``. The worker
pages through the ids, writes each page of at most :data:`~src.services.record.human.CHUNK` items
as one transaction of claims (:func:`~src.services.record.human.write_chunk`), then checkpoints.
A job that dies leaves the record ``writing`` with no active job (served ``interrupted``); the
chunks it wrote can still be undone, and a resume continues at the checkpoint: a chunk replayed
after a crash appends nothing twice (the claim's unique key is the operation, kind and subject).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.config.project_context import current_project_id
from src.core.logging import get_logger
from src.db.repos import job_items
from src.db.repos.records import new_label_operation_id
from src.db.session import async_session_factory, project_tx
from src.domain import claim_builders
from src.domain.ingest_class_sources import HUMAN_CLASS_SOURCE
from src.services.curation.label_ops.accept_merge import accept_builder
from src.services.curation.label_ops.adopt_merge import adoption_builder_for
from src.services.curation.label_ops.store import NewLabelOp, create_op_in, read_op, save_op
from src.services.jobs.service import start_job
from src.services.record.human import CHUNK, HUMAN_LABEL_WRITER, Act, write_page
from src.utils.timeutil import now_iso


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.jobs import JobRow
    from src.services.record.human import Builder, BuilderFor, Seen
    from src.tasks.runtime.context import JobContext

logger = get_logger(__name__)

KIND = 'label_op'


def _label_builder(spec: dict[str, Any], op_id: str) -> Builder:
    via = 'single' if spec['writer'] == HUMAN_LABEL_WRITER else 'batch'
    classified = {
        'class_id': spec['class_id'],
        'class_name': spec['class_name'],
        'class_source': HUMAN_CLASS_SOURCE,
    }

    def build(seen: Seen) -> Act:
        claims = claim_builders.label(
            seen.view,
            class_name=spec['class_name'],
            class_id_hint=spec['class_id'],
            label_source=spec['label_source'],
            via=via,
            op_id=op_id,
        )
        return Act(claims=claims, classified=classified)

    return build


def _move_builder(spec: dict[str, Any], op_id: str) -> Builder:
    def build(seen: Seen) -> Act:
        return Act(
            claims=claim_builders.move_to_cluster(
                seen.view,
                partition_id=spec['partition_id'],
                cluster_uid=spec['target_uid'],
                op_id=op_id,
            )
        )

    return build


def builder_for(spec: dict[str, Any]) -> BuilderFor:
    """The builder of the stored write recipe ``spec``: what each item of a page is given."""

    async def make(session: AsyncSession, op_id: str) -> Builder:
        kind = spec['kind']
        if kind == 'adopt_detector':
            return await adoption_builder_for(session, spec, op_id)
        if kind == 'accept_machine':
            return accept_builder(spec, op_id)
        if kind == 'label':
            return _label_builder(spec, op_id)
        return _move_builder(spec, op_id)

    return make


async def write_recorded(
    ids: Sequence[str], *, op: NewLabelOp, build_for: BuilderFor, job_id: uuid.UUID | None
) -> dict[str, Any]:
    """Write ``ids`` as one recorded operation in this call: inside a job that is already
    running (the auto-label loop), owned by ``job_id``, or, with ``job_id=None``, as a
    synchronous request write (the single label) that no job owns. Returns ``op_id``,
    ``updated`` and ``updated_ids``."""
    project = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        op_id = await new_label_operation_id(session)
        record = await create_op_in(session, op, op_id, job_id)
    updated_ids: list[str] = []
    for start in range(0, len(ids), CHUNK):
        page = await write_page(project, record.op_id, build_for, ids[start : start + CHUNK])
        updated_ids += page.written
    record.status = 'written'
    record.count = len(updated_ids)
    record.finished_at = now_iso()
    await save_op(record)
    logger.info('label_op_written', op_id=record.op_id, count=record.count)
    return {'updated': len(updated_ids), 'updated_ids': updated_ids, 'op_id': record.op_id}


async def start(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    op: NewLabelOp,
    spec: dict[str, Any],
    ids: list[str],
) -> tuple[uuid.UUID, JobRow]:
    """Queue the operation: the record, the target ids and the job in one transaction.
    Returns ``(op_id, job)``."""
    async with session.begin():
        op_id = await new_label_operation_id(session)

    async def rows(inner: AsyncSession, job: JobRow) -> None:
        await create_op_in(inner, op, op_id, job.id)
        await job_items.add_items(inner, job.id, ids)

    started = await start_job(
        session,
        KIND,
        project,
        params={'op_id': str(op_id), 'spec': spec, 'writer': op.writer, 'total': len(ids)},
        requested_by='api',
        with_rows=rows,
    )
    return op_id, started.job


async def run_relabel(ctx: JobContext) -> dict[str, Any]:
    """Execute the job: page by page, one chunk each, checkpoint; resumes at the checkpoint."""
    params = ctx.params
    op_id = params['op_id']
    record = await read_op(op_id)
    build_for = builder_for(params['spec'])
    cursor = ctx.resume_from or {}
    done = int(cursor.get('done', 0))
    updated = int(cursor.get('updated', 0))
    total = int(params['total'])
    while done < total:
        if ctx.cancelled():
            break
        async with ctx.session() as session:
            page = await job_items.read_items(session, ctx.job_id, start=done, limit=CHUNK)
        outcome = await write_page(current_project_id(), op_id, build_for, page)
        done += len(page)
        updated += len(outcome.written)
        await ctx.checkpoint({'done': done, 'updated': updated})
        await ctx.progress(done, total, 'writing', {'updated': updated})
    if done >= total:
        record.status = 'written'
        record.count = updated
        record.finished_at = now_iso()
        await save_op(record)
        logger.info('label_op_written', op_id=op_id, count=updated)
    return {
        'op_id': op_id,
        'updated': updated,
        'conflicts': done - updated,
        'complete': done >= total,
    }


__all__ = [
    'KIND',
    'builder_for',
    'run_relabel',
    'start',
    'write_recorded',
]
