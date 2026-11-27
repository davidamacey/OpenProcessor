"""Curation router sub-module: the today card (``{L}`` is ``/library`` of a project).

``GET {L}/today`` answers the person's day (the picks of the library's day, the photos of this day in earlier
years, whose birthday it is, up to two calendar albums, the newest memory still collecting) and writes
nothing. ``POST {L}/memories/{memory_id}/opened`` records that the person opened a memory shown today and
answers 204. Thin adapters over :mod:`src.services.library.today`; every route needs a library project
(409 ``project_not_library``).
"""

from __future__ import annotations

from fastapi import Depends, Response

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.routers.curation._common import router
from src.schemas.curation.library_today import Today
from src.services.library import today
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
