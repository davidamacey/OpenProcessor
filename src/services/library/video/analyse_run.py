"""The body of job kind ``library_video_analyse``: bind the project, open the ports, run the analysis."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from src.app.resources import job_triton_pool
from src.config.video_engine import VideoEngineSettings
from src.domain.video_analysis import COPY_FAILED, COPY_FAILED_PARAM
from src.services.jobs.bound import bound_job_project
from src.services.library.video.analyse_job import ENGINE_CLIENT, analyse
from src.services.library.video.analyse_ports import open_ports
from src.services.models.job_pool import triton_pool_if_on_demand
from src.tasks.runtime.context import JobResult


if TYPE_CHECKING:
    from src.tasks.runtime.context import JobContext, Paused, Yield

PHOTO_ENGINE_CLIENT: Final = 'photo_engine'

__all__ = ['ENGINE_CLIENT', 'PHOTO_ENGINE_CLIENT', 'run_job']


async def run_job(ctx: JobContext) -> JobResult | Paused | Yield:
    """Analyse the video ``params['image_id']`` names.

    With ``OP_VIDEO_ANALYSE=off`` the job ends at once and the ledger row stays ``pending`` (the dispatcher
    queues nothing while it is off). ``params['priority']`` is ``fresh`` or ``backlog`` (the dispatcher's order).
    ``params['analysis_copy'] == 'failed'`` says the analysis copy could not be made (the copy job started this run).
    """
    if VideoEngineSettings.from_env().analyse == 'off':
        return JobResult({'skipped': 'video analysis is off on this server'})
    async with bound_job_project(ctx) as project:
        with job_triton_pool(await triton_pool_if_on_demand(ctx)):
            ports = await open_ports(
                ctx, project, await ctx.client(ENGINE_CLIENT), await ctx.client(PHOTO_ENGINE_CLIENT)
            )
            if ports is None:
                return JobResult({'skipped': 'the video is gone'})
            return await analyse(
                ctx,
                ports,
                priority=str(ctx.params.get('priority', 'backlog')),
                copy_failed=ctx.params.get(COPY_FAILED_PARAM) == COPY_FAILED,
            )
