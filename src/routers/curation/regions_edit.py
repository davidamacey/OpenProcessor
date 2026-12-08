"""Curation router sub-module: whole-set human region edit endpoints.

``PATCH /crops/{id}/region_meta`` and ``POST /regions/batch_status``. Each validates its request and
calls one function of :mod:`src.services.curation.region_writes`, which writes the person's verdict
as claims (one state claim for every box of the set, so no later machine write can reopen it);
``POST /crops/{id}/region/undo`` withdraws the operation. Split from
:mod:`src.routers.curation.regions` (browse) so each module holds one concern.
"""

from __future__ import annotations

from typing import Any

from fastapi import HTTPException

from src.routers.curation._common import RegionProfileDep, router
from src.routers.curation._crop_write_models import (
    HUMAN_REGION_STATUS_VALUES,
    CropBatchStatusRequest,
    ItemRegionMetaRequest,
)
from src.routers.curation._error_models import REGION_PROFILE_RESPONSES
from src.routers.curation._region_write_models import (
    RegionBatchWriteResponse,
    RegionMetaPatchResponse,
)
from src.services.curation.region_box_edits import reason_builder, status_builder
from src.services.curation.region_writes import BatchWrite, write_batch, write_one


def _validate_status(region_status: str | None) -> None:
    if region_status not in HUMAN_REGION_STATUS_VALUES:
        raise HTTPException(
            status_code=400,
            detail=f'region_status must be one of {sorted(HUMAN_REGION_STATUS_VALUES)}; '
            f'got {region_status!r}',
        )


@router.patch(
    '/crops/{crop_id}/region_meta',
    response_model=None,
    responses={**REGION_PROFILE_RESPONSES, 200: {'model': RegionMetaPatchResponse}},
)
async def patch_crop_region_meta(
    crop_id: str, payload: ItemRegionMetaRequest, _profile: RegionProfileDep
) -> dict[str, Any]:
    """Patch region metadata (status / rejection reason).

    Box edits (geometry, per-box text) go through ``PUT
    /crops/{crop_id}/regions`` / ``PATCH /crops/{crop_id}/regions/{box_id}``
    -- ``region_text`` is no longer accepted here (D decision,
    2026-09-26). Only the fields present in the payload are written. Returns
    ``updated_fields`` (wire names) and ``item`` (post-write).
    """
    fields_set = payload.model_fields_set
    if not (fields_set - {'region_label_source'}):
        raise HTTPException(
            status_code=400,
            detail='at least one of region_status, region_rejection_reason must be provided',
        )
    wire_fields: list[str] = []
    if 'region_status' in fields_set:
        _validate_status(payload.region_status)
        wire_fields.append('region_status')
    if 'region_rejection_reason' in fields_set:
        wire_fields.append('region_rejection_reason')
    reason = payload.region_rejection_reason if 'region_rejection_reason' in fields_set else None
    done = await write_one(
        crop_id,
        kind='region_verdict',
        writer='human:patch_region_meta',
        params={'selected': 1, 'fields': sorted(wire_fields)},
        make=lambda op_id: (
            status_builder(
                str(payload.region_status),
                rejection_reason=reason,
                expected_revision=None,
                op_id=op_id,
            )
            if 'region_status' in fields_set
            else reason_builder(reason, expected_revision=None, op_id=op_id)
        ),
    )
    return {
        'crop_id': crop_id,
        'updated_fields': sorted(wire_fields),
        'item': done.item,
        'vector_refresh': done.vector_refresh,
    }


@router.post(
    '/regions/batch_status',
    response_model=None,
    responses={**REGION_PROFILE_RESPONSES, 200: {'model': RegionBatchWriteResponse}},
)
async def batch_set_region_status(
    payload: CropBatchStatusRequest, _profile: RegionProfileDep
) -> dict[str, Any]:
    """Bulk-set region status over many crops -- the cluster-view triage op.

    Applies the same rules as ``PATCH region_meta``: ``no_region_visible`` clears
    the boxes, ``detected`` without a box to confirm lands in ``invalid``, and a
    person's verdict is terminal. Returns ``updated``, ``conflicts``, ``invalid``
    and ``items`` (post-write rows: the wire item plus ``region_box_id: null``, a
    whole-set write being item-level).
    """
    if not payload.crop_ids:
        return BatchWrite().as_response()
    _validate_status(payload.region_status)
    done = await write_batch(
        payload.crop_ids,
        kind='region_verdict',
        writer='human:batch_set_region_status',
        params={'selected': len(payload.crop_ids), 'status': payload.region_status},
        make=lambda op_id: status_builder(
            payload.region_status, rejection_reason=None, expected_revision=None, op_id=op_id
        ),
    )
    return done.as_response()
