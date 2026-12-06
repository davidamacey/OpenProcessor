"""Run a library stage again for the photos that miss it (``POST {L}/stages/{stage}/run``).

The stages that have a job (places, meanings, plates, people assignment) work from the analysis ledger: a job takes
the photos whose row is open and nothing else, and none of them takes a parameter that means every
photo, so only ``missing`` is offered (:data:`src.domain.queue_words.STAGES`; the engine's branches have no
job to run again). One job per request: the kind's group refuses a second while one is active
(409 ``job_busy``). A stage whose queue is held is refused, because its job would wait there; the people stage is
refused (409 ``faces_off``) while face recognition is off for the library.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.job_kinds import KINDS
from src.db.repos import queue_controls
from src.db.session import project_tx
from src.domain.queue_words import PAUSED_REFUSAL, stage_of
from src.schemas.curation.config_common import JobRefWire
from src.services.jobs.service import start_job
from src.services.library.meanings import build
from src.services.library.people import face_switch
from src.services.rejections import rejection


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.queue_words import Stage
    from src.schemas.curation.library_running import StageRunRequest

REQUESTER = 'api'
PEOPLE_STAGE = 'people'
"""The stage whose job places faces: it never runs for a library whose face recognition is off."""


async def run_stage(
    session: AsyncSession, project: uuid.UUID, stage_name: str, body: StageRunRequest
) -> JobRefWire:
    """Start the stage's job; the reference of the new job."""
    stage = stage_of(stage_name)
    if stage is None:
        raise rejection(404, 'not_found', f'There is no stage named {stage_name}.')
    if body.scope not in stage.scopes:
        raise rejection(
            409, 'validation_failed', f'{stage.label} can only run for the photos that miss it.'
        )
    if stage.stage == PEOPLE_STAGE:
        await face_switch.require_faces_on(
            session, project
        )  # 409 faces_off with the served sentence
    async with project_tx(session, project):
        held = await session.run_sync(
            lambda s: queue_controls.is_paused(s, KINDS[stage.job_kind].queue)
        )
    if held:
        raise rejection(409, 'validation_failed', PAUSED_REFUSAL)
    job_id = await _start(session, project, stage)
    return JobRefWire(kind=stage.job_kind, kind_label=stage.label, id=job_id, label=stage.label)


async def _start(session: AsyncSession, project: uuid.UUID, stage: Stage) -> str:
    if stage.job_kind == build.JOB_KIND:
        return await build.start_build(session, project, None)  # refuses while meanings are off
    started = await start_job(session, stage.job_kind, project, params={}, requested_by=REQUESTER)
    return str(started.job.id)
