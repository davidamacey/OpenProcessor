"""Run lineage manifest and whitelisted artifact routes under ``/train``."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, HTTPException, Path as PathParam, Response

from src.core.store_response import store_response
from src.core.wire_json import WireJSONResponse
from src.routers.curation.train._manifest_models import RunManifest
from src.services.training import job_manifest


router = APIRouter()


@router.get('/manifest/{job_id}', response_model=None, responses={200: {'model': RunManifest}})
async def get_manifest(
    job_id: Annotated[str, PathParam(description='Training job_id from {api_prefix}/train/runs')],
) -> WireJSONResponse:
    """Return the run's manifest (lineage envelope).

    404 if the manifest doesn't exist yet — older runs that finished
    before the manifest writer landed simply lack one.
    """
    try:
        manifest = await job_manifest.read_manifest(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if manifest is None:
        raise HTTPException(status_code=404, detail=f'no manifest for job {job_id!r}')
    return WireJSONResponse(content=manifest)


# =============================================================================
# /artifacts/{job_id}/{name}
# =============================================================================


@router.get('/artifacts/{job_id}/{name}', response_class=Response)
async def get_run_artifact(
    job_id: Annotated[str, PathParam(description='Training job_id from {api_prefix}/train/runs')],
    name: Annotated[
        str,
        PathParam(
            description=(
                'Whitelisted artifact filename '
                '(see src.domain.training_keys.RUN_ARTIFACT_WHITELIST), '
                'e.g. confusion_matrix.png'
            )
        ),
    ],
) -> Response:
    """Serve one whitelisted metrics/plot artifact from a run's directory (the front sends the
    stored file this route names).

    This is the only sanctioned way to reach these files -- the server
    filesystem path itself never appears on the wire (``eval.
    confusion_matrix_url`` on ``{api_prefix}/train/status*``/``manifest``
    points here instead). 404 alike for an unwhitelisted name, an unknown
    job, or a file that hasn't been written yet — nothing here
    distinguishes those cases to a caller.
    """
    try:
        stored = await job_manifest.read_artifact(job_id, name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if stored is None:
        raise HTTPException(status_code=404, detail=f'no artifact {name!r} for job {job_id!r}')
    return store_response(stored)
