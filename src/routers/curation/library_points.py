"""Curation router sub-module: the places-of-interest download (``{L}`` is ``/library`` of a project).

``GET {L}/points`` serves what is offered, what is loaded, the last install and the license words;
``POST {L}/points/install`` starts the download and load as a job. Thin adapters over
:mod:`src.services.library.points_job`; every route needs a library project (409 ``project_not_library``).
"""

from __future__ import annotations

from fastapi import Depends, HTTPException

from src.core.db_session import DbSessionDep
from src.core.job_start_key import JobStartKey
from src.routers.curation._common import router
from src.schemas.curation.library_points import PointsInstallRequest, PointsStatus
from src.services.library import points_job
from src.services.library.scope import require_library


TAG = 'Library places'
LIBRARY = [Depends(require_library)]


@router.get('/library/points', response_model=PointsStatus, tags=[TAG], dependencies=LIBRARY)
async def get_library_points(session: DbSessionDep) -> PointsStatus:
    """The places-of-interest data set: the offer with its sizes, what is loaded, the last install with its
    progress, and the license and credit sentences."""
    return await points_job.status(session)


@router.post(
    '/library/points/install',
    status_code=202,
    response_model=PointsStatus,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def install_library_points(
    session: DbSessionDep, body: PointsInstallRequest, _job_key: JobStartKey = None
) -> PointsStatus:
    """Download and load the data set as a job, for the countries named or the whole world. While an install
    runs anywhere in the deployment, the answer is 409 with a sentence."""
    try:
        return await points_job.start(session, body)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
