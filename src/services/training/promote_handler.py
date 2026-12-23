"""The `promote` job handler: build the TensorRT engine of a validated plan, serve it, record it.

The handler rebuilds the plan the route validated from the job's parameters and runs
:func:`~src.services.training.promote_run.execute_promote`; the stored rows come from
:class:`~src.services.training.promote_job.DbPromotionRecorder`. The engine build needs TensorRT,
which only the export image carries, so the kind runs on the ``gpu_export`` queue and the export
image registers this handler with its builder (``export/promote_tasks.py``). The heavy imports
(httpx, the ONNX tools) stay inside the handler so importing this module loads none of them.

The phases the promoter reports (``exporting``, ``building``, ``loading``, ``warming``) become
``progress.stage`` values; cancel is honoured before the work starts and while the engines build (the
repository and the promotion rows are rolled back, as for a failure), not once the model is loading.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.config.project_context import bind_project
from src.core.exceptions import RequestRejectedError


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from src.services.models.engine_build import EngineBuilder
    from src.services.training.model_promote import NativeConverter
    from src.tasks.runtime.context import JobContext

REQUESTED_BY = 'job'


def make_promote_handler(
    native_converter: NativeConverter,
    engine_builder_for: Callable[[JobContext], EngineBuilder],
) -> Callable[[JobContext], Awaitable[dict[str, Any]]]:
    """The ``promote`` handler that converts the checkpoint for the frame engine with
    ``native_converter`` and builds the model's TensorRT engines with the builder
    ``engine_builder_for`` gives the job."""

    async def promote(ctx: JobContext) -> dict[str, Any]:
        return await run_promote(ctx, native_converter, engine_builder_for(ctx))

    return promote


async def run_promote(
    ctx: JobContext, native_converter: NativeConverter, engine_builder: EngineBuilder
) -> dict[str, Any]:
    """Run one ``promote`` job to its response (an exception fails the job)."""
    from src.services.projects.registry import get_project_registry
    from src.services.training import promote_job
    from src.services.training.promote_run import execute_promote

    if ctx.project_id is None or ctx.project_slug is None:
        raise ValueError('a promote job belongs to a project')
    record = await get_project_registry().lookup(ctx.project_slug)
    if record is None:
        raise LookupError(f'project {ctx.project_slug!r} no longer exists')
    plan, payload = promote_job.plan_from_params(ctx.params)
    recorder = promote_job.DbPromotionRecorder(
        ctx.session,
        project_id=ctx.project_id,
        job_id=ctx.job_id,
        plan=plan,
        requested_by=REQUESTED_BY,
    )
    steps = len(promote_job.RUNNING_PHASES)
    if ctx.cancelled():
        return {'cancelled': True}

    async def on_phase(phase: str) -> None:
        if phase in promote_job.RUNNING_PHASES:
            await ctx.progress(promote_job.RUNNING_PHASES.index(phase), steps, phase)

    with bind_project(record):
        try:
            response = await execute_promote(
                plan, payload, recorder, native_converter, engine_builder, on_phase
            )
        except RequestRejectedError:
            if ctx.cancelled():  # the stopped engine build was rolled back
                return {'cancelled': True}
            raise
    return response.model_dump()
