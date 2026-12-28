"""Tasks of lane 4A: each handler binds the job's project, builds its clients and runs the
family's existing coroutine (03d section 1, recipe step 3)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.config.engine_client import queue_class_scope
from src.tasks import jobs_a_support as support
from src.tasks.runtime.context import JobResult
from src.tasks.runtime.register import register_job


if TYPE_CHECKING:
    from src.tasks.runtime.context import JobContext


async def _ingest() -> Any:
    return await support.worker_ingest()


FACTORIES = {'ingest': _ingest}


async def reprocess(ctx: JobContext) -> JobResult:
    from src.services.curation.reprocess_job import run_reprocess

    async with support.bound_project(ctx):
        service = await (await ctx.client('ingest')).service()
        with queue_class_scope('backfill'):  # stored photos, run again
            result, with_errors = await run_reprocess(ctx, service)
        await _start_plate_pass(ctx)
    return JobResult(result, with_errors=with_errors)


async def _start_plate_pass(ctx: JobContext) -> None:
    """A reprocess of a library writes the whole-photo text of its photos: the plate pass looks at what it
    left (it starts nothing for a workspace or while nothing waits). A start that fails does not fail the
    finished reprocess; the next photo run's end starts it again."""
    from sqlalchemy.exc import SQLAlchemyError

    from src.core.exceptions import RequestRejectedError
    from src.core.logging import get_logger
    from src.services.library import plate_job

    assert ctx.project_id is not None  # a project-scoped kind
    try:
        await plate_job.start_after_run(ctx.project_id, ctx.job_id)
    except (RequestRejectedError, SQLAlchemyError, OSError) as exc:
        get_logger(__name__).warning(
            'library_chain_not_started',
            job='library_plates',
            run=str(ctx.job_id),
            error=str(exc),
        )


async def assist_run(ctx: JobContext) -> JobResult:
    from src.services.curation.assist.runner import run_assist

    async with support.bound_project(ctx):
        result, with_errors = await run_assist(ctx)
    return JobResult(result, with_errors=with_errors)


async def probe(ctx: JobContext) -> JobResult:
    from src.services.curation.probe_job import run_probe

    async with support.bound_project(ctx):
        return JobResult(await run_probe(ctx))


async def item_scores(ctx: JobContext) -> JobResult:
    from src.services.curation.item_scores.job import run_scoring_job

    async with support.bound_project(ctx):
        return JobResult(await run_scoring_job(ctx, list(ctx.params['scorers'])))


async def selection(ctx: JobContext) -> JobResult:
    from src.services.curation.selection.job import run_selection_job

    async with support.bound_project(ctx):
        return JobResult(await run_selection_job(ctx))


async def embedding_viz(ctx: JobContext) -> JobResult:
    from src.services.curation.embedding_viz import run_projection_job

    async with support.bound_project(ctx):
        return JobResult(await run_projection_job(ctx))


async def label_op(ctx: JobContext) -> JobResult:
    from src.services.curation.label_ops.record import run_relabel

    async with support.bound_project(ctx):
        return JobResult(await run_relabel(ctx))


async def label_undo(ctx: JobContext) -> JobResult:
    from src.services.curation.label_ops.undo import run_undo

    async with support.bound_project(ctx):
        return JobResult(await run_undo(ctx))


register_job('reprocess', reprocess, client_factories=FACTORIES)
register_job('assist_run', assist_run)
register_job('probe', probe)
register_job('item_scores', item_scores)
register_job('selection', selection)
register_job('embedding_viz', embedding_viz)
register_job('label_op', label_op)
register_job('label_undo', label_undo)
