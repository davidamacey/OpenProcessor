"""``POST /train/start`` and ``POST /train/start_campaign``."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, status
from pydantic import BaseModel

from src.core.db_session import DbSessionDep
from src.core.job_start_key import JobStartKey
from src.routers.curation.train._export_ref import export_not_found
from src.services.curation.export_support import ExportNotFoundError
from src.services.training import job_campaigns, jobs as train_jobs
from src.services.training.job_models import TrainCampaignSpec, TrainStartRequest
from src.services.training.preflight_checks import PreflightReport
from src.services.training.preflight_run import (
    refuse_empty_val_split,
    refuse_export_class_map_missing,
    refuse_unknown_augmentation_preset,
    run_preflight,
)


router = APIRouter()


class StartTrainResponse(BaseModel):
    job_id: str
    preflight: PreflightReport


@router.post(
    '/start',
    response_model=StartTrainResponse,
    status_code=status.HTTP_201_CREATED,
)
async def start_train(
    request: TrainStartRequest,
    session: DbSessionDep,
    force: Annotated[bool, Query(description='Bypass blocking preflight checks')] = False,
    _job_key: JobStartKey = None,
) -> StartTrainResponse:
    """Validate, run preflight, and queue the run as a ``train`` job.

    Returns 422 with the full preflight report if any check is blocking
    and ``force=False``; 422 for an unknown augmentation preset and 422
    ``empty_val_split`` (empty validation split) and 422 ``export_class_map_missing`` (an export
    whose classes do not resolve to project classes by name) even with ``force``, and 422
    ``export_not_found``
    for a ``dataset_export`` the project does not have. The trainer consumes the ``gpu_train`` queue.
    """
    refuse_unknown_augmentation_preset(request.augmentation)
    try:
        spec = await train_jobs.run_spec(request)
    except ExportNotFoundError as exc:
        raise export_not_found(exc) from exc
    report = await run_preflight(spec, session)
    refuse_empty_val_split(report)
    refuse_export_class_map_missing(report)
    # Active run gets 409 specifically (precedes the generic 422). Without
    # ``force``, active-run is non-overridable: the trainer only handles
    # one run at a time.
    active_check = next(
        (c for c in report.checks if c.name == 'active_run' and c.severity == 'block'),
        None,
    )
    if active_check is not None and not force:
        raise HTTPException(
            status_code=409,
            detail={'message': active_check.message, 'preflight': report.model_dump()},
        )
    if report.blocked and not force:
        raise HTTPException(
            status_code=422,
            detail={'message': 'preflight blocked', 'preflight': report.model_dump()},
        )
    try:
        job_id = await train_jobs.start_run(session, spec)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return StartTrainResponse(job_id=job_id, preflight=report)


class StartCampaignResponse(BaseModel):
    campaign_id: str
    job_ids: list[str]


@router.post(
    '/start_campaign',
    response_model=StartCampaignResponse,
    status_code=status.HTTP_201_CREATED,
)
async def start_campaign(
    campaign: TrainCampaignSpec,
    session: DbSessionDep,
    force: Annotated[bool, Query(description='Bypass blocking preflight checks')] = False,
    _job_key: JobStartKey = None,
) -> StartCampaignResponse:
    """Submit a multi-size training campaign.

    Preflight runs once on a synthetic spec built from the first run; the
    rest of the runs share the same dataset / class set so a single
    preflight covers them all.
    """
    if not campaign.runs:
        raise HTTPException(status_code=400, detail='campaign requires at least one run')
    refuse_unknown_augmentation_preset(campaign.augmentation)

    try:
        dataset = await train_jobs.resolve_dataset(campaign.dataset_export)
    except ExportNotFoundError as exc:
        raise export_not_found(exc) from exc
    probe_spec = job_campaigns.run_spec_of(campaign, campaign.runs[0], dataset)
    report = await run_preflight(probe_spec, session)
    refuse_empty_val_split(report)
    refuse_export_class_map_missing(report)
    if report.blocked and not force:
        raise HTTPException(
            status_code=422,
            detail={'message': 'preflight blocked', 'preflight': report.model_dump()},
        )

    try:
        campaign_id, job_ids = await job_campaigns.write_campaign(session, campaign, dataset)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return StartCampaignResponse(campaign_id=campaign_id, job_ids=job_ids)
