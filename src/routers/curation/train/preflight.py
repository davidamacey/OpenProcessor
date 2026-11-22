"""``POST /train/preflight``; the checks themselves are in
:mod:`src.services.training.preflight_run`."""

from __future__ import annotations

from fastapi import APIRouter

from src.core.db_session import DbSessionDep
from src.routers._read_only import READ_ONLY_POST
from src.routers.curation.train._export_ref import export_not_found
from src.services.curation.export_support import ExportNotFoundError
from src.services.training import jobs as train_jobs
from src.services.training.job_models import TrainStartRequest
from src.services.training.preflight_checks import PreflightReport
from src.services.training.preflight_run import run_preflight


router = APIRouter()


@router.post('/preflight', response_model=PreflightReport, openapi_extra=READ_ONLY_POST)
async def preflight(request: TrainStartRequest, session: DbSessionDep) -> PreflightReport:
    """Run every preflight gate and return the bundled report.

    The frontend uses this for inline validation while the user is
    filling the form (no side effects). ``/start`` calls this internally.
    ``422 export_not_found`` when ``dataset_export`` names no export of this project.
    """
    try:
        spec = await train_jobs.run_spec(request)
    except ExportNotFoundError as exc:
        raise export_not_found(exc) from exc
    return await run_preflight(spec, session)
