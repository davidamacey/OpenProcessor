"""Curation router sub-module — undo of the human edits that aren't class
writes: region writes and VLM-suggestion and probe dismissals.

Each of these acts is an operation whose claims carry its id. The routes here withdraw the claims
of the item's newest operation that holds a live claim of the kind asked for (a box or region
claim, a dismissal), the way ``POST /crops/{id}/label/undo`` does for class decisions.
"""

from __future__ import annotations

from typing import Any

from fastapi import HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from src.config.batch_sync import batch_sync_max
from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.core.job_start_key import JobStartKey
from src.domain.claim_kinds import ClaimKind
from src.routers.curation._batch_job_models import BatchJobAccepted
from src.routers.curation._common import RegionProfileDep, router
from src.routers.curation._error_models import REGION_PROFILE_RESPONSES
from src.schemas.curation.label_ops import CropUndoBatchResponse
from src.services.curation.label_undo import (
    REGION_CLAIM_KINDS,
    item_by_id,
    items_by_ids,
    queue_region_undo_job,
    step_back,
)


UNDO_BATCH_MAX_IDS = 5000


class CropRegionUndoBatchRequest(BaseModel):
    """Undo the most recent human region write on each crop."""

    model_config = ConfigDict(extra='forbid')

    crop_ids: list[str] = Field(..., min_length=1, max_length=UNDO_BATCH_MAX_IDS)


async def _undo_one(crop_id: str, kinds: frozenset[ClaimKind], nothing: str) -> dict[str, Any]:
    result = await step_back([crop_id], require_history=True, kinds=kinds)
    if result.not_found:
        raise HTTPException(status_code=404, detail=f'crop not found: {crop_id}')
    if result.nothing_to_undo:
        raise HTTPException(status_code=409, detail=f'{nothing} {crop_id}')
    return await item_by_id(crop_id)


@router.post('/crops/{crop_id}/region/undo', responses=REGION_PROFILE_RESPONSES)
async def undo_crop_region(crop_id: str, _profile: RegionProfileDep) -> dict[str, Any]:
    """Restore the crop's region to its state before its most recent human
    region write (confirm, reject, false positive, box edit, status or text
    change). Repeated calls step back through successive writes. Returns
    the restored item (shared wire format). ``409`` when the crop has no
    human region write left to undo."""
    return await _undo_one(crop_id, REGION_CLAIM_KINDS, 'nothing to undo for crop region')


@router.post(
    '/crops/region/undo_batch',
    response_model=None,
    responses={
        **REGION_PROFILE_RESPONSES,
        200: {'model': CropUndoBatchResponse},
        202: {'model': BatchJobAccepted},
    },
)
async def undo_crop_regions(
    payload: CropRegionUndoBatchRequest,
    session: DbSessionDep,
    _profile: RegionProfileDep,
    _job_key: JobStartKey = None,
) -> CropUndoBatchResponse | JSONResponse:
    """Batch form of ``POST /crops/{crop_id}/region/undo`` — undo a bulk
    region write by passing the same ``crop_ids``. Each crop is stepped back
    independently, in chunks of 1,000. Returns ``items`` (restored wire
    items), ``undone``, and per-crop ``nothing_to_undo`` / ``not_found`` id
    lists. ``409`` when no crop had anything to undo.

    More than ``OP_BATCH_SYNC_MAX`` crops (default 500) are queued instead:
    ``202`` with ``job_id``; the job's ``result`` at ``GET /jobs/{job_id}``
    carries the same id lists without ``items``."""
    crop_ids = list(dict.fromkeys(payload.crop_ids))
    if len(crop_ids) > batch_sync_max():
        job = await queue_region_undo_job(session, current_project_id(), crop_ids)
        accepted = BatchJobAccepted(job_id=str(job.id), status=job.status)
        return JSONResponse(status_code=202, content=accepted.model_dump())
    result = await step_back(crop_ids, require_history=True, kinds=REGION_CLAIM_KINDS)
    if not result.undone and result.nothing_to_undo and not result.not_found:
        raise HTTPException(status_code=409, detail='nothing to undo for any crop region')
    return CropUndoBatchResponse(
        items=await items_by_ids(result.undone),
        undone=len(result.undone),
        nothing_to_undo=result.nothing_to_undo,
        not_found=result.not_found,
    )


@router.post('/crops/{crop_id}/vlm_dismiss/undo')
async def undo_vlm_dismiss(crop_id: str) -> dict[str, Any]:
    """Undo the most recent ``POST /crops/{crop_id}/vlm_dismiss``: the
    dismissed VLM suggestion is live again (``vlm_proposed_class_*`` /
    ``proposed_class_*`` apply it). Returns the restored item; ``409`` when
    there is no dismissal left to undo."""
    return await _undo_one(
        crop_id, frozenset({ClaimKind.VLM_DISMISSED}), 'no VLM dismissal to undo for crop'
    )


@router.post('/crops/{crop_id}/probe_dismiss/undo')
async def undo_probe_dismiss(crop_id: str) -> dict[str, Any]:
    """Undo the most recent ``POST /crops/{crop_id}/probe_dismiss``: the item is back in the
    Disagreements queue while the model still disagrees. Returns the restored item; ``409``
    when there is no dismissal left to undo."""
    return await _undo_one(
        crop_id, frozenset({ClaimKind.PROBE_DISMISSED}), 'no probe dismissal to undo for crop'
    )
