"""Send a library selection to a labeling project: a thin adapter over
:mod:`src.services.library.send_to_project`. The job it starts is followed through the generic jobs
route of the library."""

from __future__ import annotations

from fastapi import Depends, HTTPException

from src.config.project_context import current_project_id
from src.core.job_start_key import JobStartKey
from src.db.queries.item_filter import FilterNotMovedError
from src.routers.curation._common import router
from src.schemas.curation.library_people import SendToProjectRequest, SendToProjectResponse
from src.services.library.scope import require_library
from src.services.library.send_to_project import send_to_project


LibraryGuard = Depends(require_library)


@router.post(
    '/library/send_to_project', response_model=SendToProjectResponse, dependencies=[LibraryGuard]
)
async def send_selection_to_project(
    request: SendToProjectRequest, _job_key: JobStartKey = None
) -> SendToProjectResponse:
    """Copy a selection into a workspace project (new, or an existing active one). A dry run
    answers how many photos, objects and classes (by name) would be copied; without `dry_run` it
    answers the job that copies them (`job_id`, followed with `GET /jobs/{job_id}`). Photos whose
    content the project already holds are not copied again. Faces and people do not cross."""
    try:
        return await send_to_project(current_project_id(), request)
    except (ValueError, FilterNotMovedError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
