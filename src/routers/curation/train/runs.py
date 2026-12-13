"""Run status, listing, log tail and cancel routes under ``/train``."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, HTTPException, Path as PathParam, Query
from pydantic import BaseModel

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.routers.curation._cursor_params import CursorQ, cursor_refused
from src.services.curation.list_cursor import CursorError
from src.services.training import job_campaigns, jobs as train_jobs, promote_job
from src.services.training.job_models import TrainJobStatus


router = APIRouter()


@router.get('/status', response_model=TrainJobStatus | None)
async def latest_status() -> TrainJobStatus | None:
    """Return the running run, else the oldest queued one, else the most recent run.

    Returns ``null`` (HTTP 200) if there are no runs yet.
    """
    return await train_jobs.get_active_job()


@router.get('/status/{job_id}', response_model=TrainJobStatus)
async def status_by_id(
    job_id: Annotated[str, PathParam(description='Training job_id')],
    session: DbSessionDep,
) -> TrainJobStatus:
    """Return one run's status.

    404 if the project has no run with that id.
    """
    try:
        result = await train_jobs.read_status(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if result is None:
        raise HTTPException(status_code=404, detail=f'job_id not found: {job_id}')
    latest = await promote_job.latest_for_run(session, current_project_id(), job_id)
    return result.model_copy(update={'promote': None if latest is None else latest.model_dump()})


class RunsListResponse(BaseModel):
    items: list[TrainJobStatus]
    total: int
    next_cursor: str | None


@router.get('/runs', response_model=RunsListResponse)
async def list_runs_endpoint(
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    cursor: CursorQ = None,
) -> RunsListResponse:
    """Paginated past-runs list (newest first). ``next_cursor`` is the cursor of the next page
    (``null`` on the last); a cursor this route did not serve is 400 ``cursor_invalid``."""
    try:
        items, next_cursor = await train_jobs.list_runs(limit=limit, cursor=cursor)
    except CursorError as exc:
        raise cursor_refused(exc) from exc
    return RunsListResponse(
        items=items, total=await train_jobs.count_runs(), next_cursor=next_cursor
    )


class LogTailResponse(BaseModel):
    job_id: str
    lines: list[str]


@router.get('/log/tail/{job_id}', response_model=LogTailResponse)
async def tail_log(
    job_id: Annotated[str, PathParam(description='Training job_id')],
    lines: Annotated[int, Query(ge=1, le=5000)] = 200,
) -> LogTailResponse:
    """Return the last N lines of the run log."""
    try:
        out = await train_jobs.tail_run_log(job_id, lines=lines)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return LogTailResponse(job_id=job_id, lines=out)


class CancelResponse(BaseModel):
    cancelled: bool
    job_id: str


@router.post('/cancel/{job_id}', response_model=CancelResponse)
async def cancel_run(
    job_id: Annotated[str, PathParam(description='Training job_id')],
) -> CancelResponse:
    """Cancel the run: at once while queued, at the next epoch boundary while running."""
    try:
        found = await train_jobs.cancel_run(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not found:
        raise HTTPException(status_code=404, detail=f'job_id not found: {job_id}')
    return CancelResponse(cancelled=True, job_id=job_id)


class CancelCampaignResponse(BaseModel):
    cancelled: int
    campaign_id: str


@router.post('/cancel_campaign/{campaign_id}', response_model=CancelCampaignResponse)
async def cancel_campaign_endpoint(
    campaign_id: Annotated[str, PathParam(description='Campaign id')],
) -> CancelCampaignResponse:
    """Cancel every non-terminal job in a campaign."""
    try:
        n = await job_campaigns.cancel_campaign(campaign_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return CancelCampaignResponse(cancelled=n, campaign_id=campaign_id)
