"""Handler of ``region_fp_centroids``: rebuild the false-positive centroids, then optionally pull
tight matches into the false-positive state.

Runs in a worker with the project's scope bound by the job wrapper; it binds the project's record
for the centroid store. A refusal (no project, a project with no box vectors) fails the job as
``run_refused``, as ``cluster_run`` does.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.config.project_context import bind_project
from src.domain.job_failure import JobFailedError
from src.services.clustering.region_fp import (
    auto_assign_fp_from_centroids,
    build_region_fp_centroids,
)
from src.services.clustering.run import RunRefusedError
from src.services.projects.script_binding import resolve_project


if TYPE_CHECKING:
    from src.tasks.runtime.context import JobContext


async def region_fp_centroids(ctx: JobContext) -> dict[str, Any]:
    try:
        return await _region_fp_centroids(ctx)
    except RunRefusedError as exc:
        raise JobFailedError('run_refused', str(exc)) from exc


async def _region_fp_centroids(ctx: JobContext) -> dict[str, Any]:
    if ctx.project_slug is None or ctx.project_id is None:
        raise RunRefusedError('region_fp_centroids needs a project')
    threshold = float(ctx.params.get('auto_fp_threshold') or 0.0)
    record = await resolve_project(ctx.project_slug)
    with bind_project(record):
        await ctx.progress(0, None, 'build')
        async with ctx.session() as session:
            result: dict[str, Any] = {
                'fp_centroids': await build_region_fp_centroids(session, ctx.project_id)
            }
        if threshold > 0 and not ctx.cancelled():
            await ctx.progress(0, None, 'auto_fp')
            result['auto_fp'] = await auto_assign_fp_from_centroids(
                ctx.session, ctx.project_id, threshold=threshold
            )
    return {'status': 'success', **result}
