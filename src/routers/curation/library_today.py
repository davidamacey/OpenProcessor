"""Curation router sub-module: the today card (``{L}`` is ``/library`` of a project).

``GET {L}/today`` answers the person's day (the picks of the library's day, the photos of this day in earlier
years, whose birthday it is, up to two calendar albums, the newest memory still collecting) and writes
nothing. ``POST {L}/memories/{memory_id}/opened`` records that the person opened a memory shown today and
answers 204. ``GET`` and ``PATCH {L}/memories_ranking`` and ``POST {L}/memories_ranking/fit`` serve the learned
ranking (not under ``{L}/memories/``, where ``{L}/memories/{memory_id}`` would shadow them). Thin adapters over
:mod:`src.services.library.today` and :mod:`src.services.library.memories.ranking`; every route needs a library project
(409 ``project_not_library``).
"""

from __future__ import annotations

from fastapi import Depends, Response

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.routers.curation._common import router
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_today import RankingPatch, RankingStatus, Today
from src.services.library import today
from src.services.library.memories import ranking
from src.services.library.scope import require_library


TAG = 'Library today'
LIBRARY = [Depends(require_library)]


@router.get('/library/today', response_model=Today, tags=[TAG], dependencies=LIBRARY)
async def get_today(session: DbSessionDep) -> Today:
    """Today's memories each with the reason it is shown, the photos of this day in earlier years, the
    birthdays of the day, at most two albums the calendar suggests, and the newest memory still collecting.
    Every part is checked against the library's rules when read."""
    return await today.get_today(session, current_project_id())


@router.post(
    '/library/memories/{memory_id}/opened',
    status_code=204,
    response_class=Response,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def memory_opened(session: DbSessionDep, memory_id: str) -> Response:
    """The person opened a memory shown today. Nothing is recorded for a memory that was not picked today."""
    await today.mark_opened(session, current_project_id(), memory_id)
    return Response(status_code=204)


@router.get(
    '/library/memories_ranking', response_model=RankingStatus, tags=[TAG], dependencies=LIBRARY
)
async def get_memories_ranking(session: DbSessionDep) -> RankingStatus:
    """Where the learned ranking stands: its state, the numbers of the last fit, the weights in force and one
    sentence for each kind of memory the person has decided five of. The ranking only changes which memories
    are shown first; it is off until the person turns it on."""
    return await ranking.status(session, current_project_id())


@router.patch(
    '/library/memories_ranking', response_model=RankingStatus, tags=[TAG], dependencies=LIBRARY
)
async def patch_memories_ranking(session: DbSessionDep, body: RankingPatch) -> RankingStatus:
    """Turn the learned ranking on (only while a fit is offered) or off; `reset` is off and forgets the fit.
    409 `validation_failed` with the served sentence when `on` is asked and no fit is offered."""
    return await ranking.patch(session, current_project_id(), body)


@router.post(
    '/library/memories_ranking/fit', response_model=JobRefWire, tags=[TAG], dependencies=LIBRARY
)
async def start_memories_ranking_fit(session: DbSessionDep) -> JobRefWire:
    """Fit the weights of the memory score to the memories the person saved and dismissed. 409 `job_busy`
    while a fit runs."""
    job_id = await ranking.start(session, current_project_id())
    return JobRefWire(
        kind=ranking.JOB_KIND, kind_label=ranking.JOB_LABEL, id=job_id, label=ranking.JOB_LABEL
    )
