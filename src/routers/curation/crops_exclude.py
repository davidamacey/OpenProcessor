"""Curation router sub-module — item (crop) exclude, un-exclude and review-dismiss."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import HTTPException

from src.core.db_session import DbSessionDep
from src.routers.curation._common import router
from src.routers.curation._crop_write_models import CropExcludeRequest, CropUnexcludeRequest
from src.routers.curation._selection import SelectionTargets, selected_crop_ids
from src.routers.curation._selection_write_models import (
    BatchExcludeResponse,
    BatchUnexcludeResponse,
    SelectionDryRunResponse,
)
from src.schemas.curation.exclusion import ExcludeReasonList, exclude_reason_list
from src.services.curation.exclusion import exclude_items, restore_items
from src.services.curation.label_undo import CropNotFoundError, review_dismiss


def _target(payload: SelectionTargets) -> Literal['crop_ids', 'selection']:
    return 'crop_ids' if payload.crop_ids is not None else 'selection'


@router.get('/exclude_reasons', response_model=ExcludeReasonList, tags=['Crops'])
async def list_exclude_reasons() -> ExcludeReasonList:
    """The reasons an item can be excluded for, in display order, with their labels."""
    return exclude_reason_list()


@router.post(
    '/crops/batch_exclude',
    response_model=None,
    responses={200: {'model': BatchExcludeResponse | SelectionDryRunResponse}},
)
async def batch_exclude_crops(
    payload: CropExcludeRequest,
    session: DbSessionDep,
) -> dict[str, Any]:
    """Exclude crops from training + clustering (reversible).

    Writes an ``excluded`` claim for each crop; the crop keeps its place in the
    serving partition. The residual-pool fetch, the trainer export, the cluster
    listing, and the default crop browse all leave an excluded crop out, so it
    never re-appears in a cluster or training set until it's un-excluded.

    Non-destructive: the crop's record stays for audit and provenance, and its
    earlier class decision is still in the log, so un-exclude brings it back.
    ``reason`` defaults to ``'ignore'``; pass a tag like
    ``'blurry'`` to record why (e.g. a whole cluster of blurry items).
    ``errors`` counts the crops that no longer exist.
    """
    ids = await selected_crop_ids(session, payload)
    if payload.dry_run:
        return {'dry_run': True, 'selected': len(ids)}
    if not ids:
        return {'excluded': 0, 'updated_ids': [], 'errors': 0, 'op_id': None}
    result = await exclude_items(ids, reason=payload.reason or 'ignore', target=_target(payload))
    return {
        'excluded': len(result.changed),
        'updated_ids': result.changed,
        'errors': len(result.missing),
        'op_id': result.op_id,
    }


@router.post(
    '/crops/batch_unexclude',
    response_model=None,
    responses={200: {'model': BatchUnexcludeResponse | SelectionDryRunResponse}},
)
async def batch_unexclude_crops(
    payload: CropUnexcludeRequest,
    session: DbSessionDep,
) -> dict[str, Any]:
    """Reverse an exclusion (Undo path for Ignore).

    Writes a ``restored`` claim: the crop is counted again and the class decision
    it had before the exclusion stands; it never left its cluster. Crops that aren't
    excluded are left untouched. ``errors`` counts the crops that no longer exist.
    """
    ids = await selected_crop_ids(session, payload)
    if payload.dry_run:
        return {'dry_run': True, 'selected': len(ids)}
    if not ids:
        return {'unexcluded': 0, 'updated_ids': [], 'errors': 0, 'op_id': None}
    result = await restore_items(ids, target=_target(payload))
    return {
        'unexcluded': len(result.changed),
        'updated_ids': result.changed,
        'errors': len(result.missing),
        'op_id': result.op_id,
    }


@router.post('/crops/{crop_id}/review_dismiss')
async def review_dismiss_crop(crop_id: str) -> dict[str, Any]:
    """Permanently dismiss a crop from every /review queue.

    A review-dismissal claim: the review queues skip the crop until
    ``POST /crops/{crop_id}/review_undismiss`` writes the opposite claim. The crop's
    underlying class / region state is left intact — only the review
    visibility changes.
    """
    try:
        await review_dismiss(crop_id)
    except CropNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f'crop not found: {crop_id}') from exc
    return {'crop_id': crop_id, 'dismissed': True}
