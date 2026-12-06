"""Curation router sub-module: the queues page of a library.

``GET {L}/queues`` shows the queues a person may hold, this library's jobs in each by state and the
stages that can run again. A pause is deployment-wide (one server, one machine): ``POST
{L}/queues/{queue}/pause`` and ``.../resume`` change it for every library and answer the same view. ``POST
{L}/queues/{queue}/clear_failed`` removes this library's failed jobs of the queue after the served count is
confirmed. ``POST {L}/stages/{stage}/run`` starts a stage's job again for the photos that miss it. Every route needs a library project (409 ``project_not_library``).
"""

from __future__ import annotations

from fastapi import Depends

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.core.job_start_key import JobStartKey
from src.routers.curation._common import router
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_running import ClearFailedRequest, Queues, StageRunRequest
from src.services.jobs import queue_controls
from src.services.library import stage_runs
from src.services.library.scope import require_library


TAG = 'Library queues'
LIBRARY = [Depends(require_library)]


@router.get('/library/queues', response_model=Queues, tags=[TAG], dependencies=LIBRARY)
async def get_library_queues(session: DbSessionDep) -> Queues:
    """The pausable queues with this library's jobs by state, and the stages that can run again."""
    return await queue_controls.read_queues(session, current_project_id())


@router.post(
    '/library/queues/{queue}/pause', response_model=Queues, tags=[TAG], dependencies=LIBRARY
)
async def pause_library_queue(session: DbSessionDep, queue: str) -> Queues:
    """Hold the queue for every library on this server. A running job of a pausable kind is asked to pause at its
    next step and comes back when the queue is resumed; any other running job finishes. Idempotent. 404
    `not_found` for a queue that cannot be held."""
    return await queue_controls.pause_queue(session, current_project_id(), queue)


@router.post(
    '/library/queues/{queue}/resume', response_model=Queues, tags=[TAG], dependencies=LIBRARY
)
async def resume_library_queue(session: DbSessionDep, queue: str) -> Queues:
    """Release the queue; its waiting jobs are sent again within one reaper tick. Idempotent."""
    return await queue_controls.resume_queue(session, current_project_id(), queue)


@router.post(
    '/library/queues/{queue}/clear_failed', response_model=Queues, tags=[TAG], dependencies=LIBRARY
)
async def clear_library_failed_jobs(
    session: DbSessionDep, queue: str, body: ClearFailedRequest
) -> Queues:
    """Remove this library's failed jobs of the queue's kinds. 409 `confirm_mismatch` when `confirm_count`
    is not the number of failed jobs now; a failed job a run or an import still points at is kept."""
    return await queue_controls.clear_failed(
        session, current_project_id(), queue, body.confirm_count
    )


@router.post(
    '/library/stages/{stage}/run',
    response_model=JobRefWire,
    status_code=202,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def run_library_stage(
    session: DbSessionDep, stage: str, body: StageRunRequest, _job_key: JobStartKey = None
) -> JobRefWire:
    """Run a stage again for the photos that miss it (`scope` `missing`). 409 `validation_failed` for a
    scope the stage does not offer (see `scopes` of `GET {L}/queues`) or while its queue is paused,
    409 `job_busy` while its job runs, 404 `not_found` for an unknown stage."""
    return await stage_runs.run_stage(session, current_project_id(), stage, body)
