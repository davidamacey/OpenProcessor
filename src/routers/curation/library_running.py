"""Curation router sub-module: running the library (``{L}`` is ``/library`` of a project).

``GET {L}/statistics`` serves the last statistics snapshot (counts, bytes, photos per year, photos added per day)
and never counts; ``POST {L}/statistics/refresh`` starts the job that counts again, or answers the job already
running. ``GET {L}/outbound`` serves what can leave this host and its state. ``GET {L}/health_report`` serves
the nightly check's findings (the open ones, or with `closed=true` every one), ``POST {L}/health_report/run`` starts
the check now and ``POST {L}/health_report/{finding_id}/dismiss`` hides a finding or shows it again. Thin adapters over
:mod:`src.services.library.statistics` and :mod:`src.services.library.health_report`; every route needs a library
project (409 ``project_not_library``).
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, HTTPException, Query

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.routers.curation._common import router
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_organise import PageQuery
from src.schemas.curation.library_running import (
    HealthDismissRequest,
    HealthReport,
    LibraryStatistics,
    Outbound,
)
from src.services.curation.list_cursor import CursorError
from src.services.library import health_report, outbound, statistics
from src.services.library.scope import require_library


TAG = 'Library running'
PAGE = 50
PageParams = Annotated[PageQuery, Query()]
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


@router.get('/library/health_report', response_model=HealthReport, tags=[TAG], dependencies=LIBRARY)
async def get_health_report(
    session: DbSessionDep,
    page: PageParams,
    closed: Annotated[
        bool,
        Query(
            description='False (default): the open findings. True: every finding, the dismissed and '
            'resolved ones too ("show all").'
        ),
    ] = False,
) -> HealthReport:
    """What the nightly check found, newest first, with the last run's time and whether it stopped at its
    time limit. A request reads stored findings and counts none."""
    try:
        return await health_report.read_report(
            session, current_project_id(), everything=closed, cursor=page.cursor, limit=page.limit
        )
    except CursorError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post(
    '/library/health_report/run',
    status_code=202,
    response_model=JobRefWire,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def run_health_check(session: DbSessionDep) -> JobRefWire:
    """Run the check now (a job). While one runs, the answer is that running job."""
    return await health_report.start_run(session, current_project_id())


@router.post(
    '/library/health_report/{finding_id}/dismiss',
    response_model=HealthReport,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def dismiss_health_finding(
    finding_id: str, body: HealthDismissRequest, session: DbSessionDep
) -> HealthReport:
    """Hide a finding (`dismissed` true) or show it again (false). A hidden finding stays hidden while the
    problem lasts; one a later run sees fixed is marked resolved. The answer is the open list as it reads now."""
    return await health_report.set_dismissed(
        session, current_project_id(), finding_id, dismissed=body.dismissed, limit=PAGE
    )
