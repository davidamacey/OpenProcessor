"""The body of job kind ``library_video_analyse``: bind the project, open the ports, run the analysis."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from src.app.resources import job_model_pool
from src.config.video_engine import VideoEngineSettings
from src.domain.video_analysis import COPY_FAILED, COPY_FAILED_PARAM
from src.services import engine_inference
from src.services.jobs.bound import bound_job_project
from src.services.library.video.analyse_choice import Refusal, resolve_run
from src.services.library.video.analyse_job import ENGINE_CLIENT, analyse, refuse_choice
from src.services.library.video.analyse_ports import open_db, open_ports
from src.services.models.job_pool import model_pool_for_job
from src.services.models.model_wait import naming_refused_sign_in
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
    An engine that refuses the server's sign-in, on a read this start makes too, fails the job
    ``engine_credentials_refused``.
    The run's tasks are resolved first, and a choice that cannot run ends the job with the video refused (nothing
    stored is touched).
    """
    if VideoEngineSettings.from_env().analyse == 'off':
        return JobResult({'skipped': 'video analysis is off on this server'})
    with naming_refused_sign_in():
        async with bound_job_project(ctx) as project:
            with job_model_pool(await model_pool_for_job(ctx)):
                opened = await open_db(ctx, project)
                if opened is None:
                    return JobResult({'skipped': 'the video is gone'})
                db, facts = opened
                if facts.trashed:
                    return JobResult({'skipped': 'the video is gone or in the trash'})
                plan = await resolve_run(db, facts)
                if isinstance(plan, Refusal):
                    return await refuse_choice(db, facts, plan.code)
                pose = await engine_inference.pose_spec() if plan.choice.runs('pose') else None
                await db.open_boxes(plan, pose)
                ports = open_ports(
                    ctx,
                    project,
                    await ctx.client(ENGINE_CLIENT),
                    await ctx.client(PHOTO_ENGINE_CLIENT),
                    db,
                    facts,
                    plan,
                    pose,
                )
                return await analyse(
                    ctx,
                    ports,
                    priority=str(ctx.params.get('priority', 'backlog')),
                    copy_failed=ctx.params.get(COPY_FAILED_PARAM) == COPY_FAILED,
                )
