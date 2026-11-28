"""Curation router sub-module: running the library (``{L}`` is ``/library`` of a project).

``GET {L}/statistics`` serves the last statistics snapshot (counts, bytes, photos per year, photos added per day)
and never counts; ``POST {L}/statistics/refresh`` starts the job that counts again, or answers the job already
running. ``GET {L}/outbound`` serves what can leave this host and its state. Thin adapters over :mod:`src.services.library.statistics`; every route needs a library project (409
``project_not_library``).
"""

from __future__ import annotations

from fastapi import Depends

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.routers.curation._common import router
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_running import LibraryStatistics, Outbound
from src.services.library import outbound, statistics
from src.services.library.scope import require_library


TAG = 'Library running'
LIBRARY = [Depends(require_library)]


@router.get(
    '/library/statistics', response_model=LibraryStatistics, tags=[TAG], dependencies=LIBRARY
)
async def get_library_statistics(session: DbSessionDep) -> LibraryStatistics:
    """The last snapshot with the time it was computed, or zeros and a null `computed_at` before the first."""
    return await statistics.get_statistics(session, current_project_id())


@router.post(
    '/library/statistics/refresh',
    status_code=202,
    response_model=JobRefWire,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def refresh_library_statistics(session: DbSessionDep) -> JobRefWire:
    """Count the library again (a job). While one runs, the answer is that running job."""
    return await statistics.start_refresh(session, current_project_id())


@router.get('/library/outbound', response_model=Outbound, tags=[TAG], dependencies=LIBRARY)
async def get_library_outbound(session: DbSessionDep) -> Outbound:
    """Every place the product can send data off this host with its state now (on, off or not set up), what is
    sent, the setting and where to change it. Derived from the real settings; nothing here is kept by hand."""
    return await outbound.read_outbound(session, current_project_id())
