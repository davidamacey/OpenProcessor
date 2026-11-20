"""Curation router sub-module: move or resize an item's box, and undo it."""

from __future__ import annotations

from typing import Any

from src.routers.curation._common import router
from src.routers.curation._item_write_models import GeometryWritten
from src.schemas.curation.config_common import ApiErrorResponse
from src.schemas.curation.images import GeometryPatchRequest, GeometryUndoRequest
from src.services.curation.item_geometry import GeometryResult, edit_geometry, undo_geometry


_ERRORS: dict[int | str, dict[str, Any]] = {
    404: {'model': ApiErrorResponse},
    409: {'model': ApiErrorResponse},
    422: {'model': ApiErrorResponse},
}


def _written(result: GeometryResult) -> dict[str, Any]:
    return {
        'item': result.item,
        'image_boxes': [b.model_dump(mode='json') for b in result.boxes],
        'embedding_state': result.embed.state,
        'embedding_message': result.embed.message,
    }


@router.patch(
    '/crops/{crop_id}/geometry',
    response_model=None,
    responses={200: {'model': GeometryWritten}, **_ERRORS},
    tags=['Crops'],
)
async def patch_geometry(crop_id: str, payload: GeometryPatchRequest) -> dict[str, Any]:
    """Move or resize an item's box. `expected_geometry_revision` is the revision the editor
    holds (0 for an item never edited); a stale one is `409 geometry_conflict` carrying the
    current item. Region boxes the new box would leave outside it are `422 regions_outside_item`
    until they are listed in `drop_region_box_ids`. The move is one operation of claims; the item's
    vector of the old box is never read again, and the request embeds the new box: the answer is
    `embedding_state: embedded`, or `deferred` with `embedding_message` when the encoder could not."""
    result = await edit_geometry(
        crop_id,
        bbox=payload.bbox_norm,
        expected_revision=payload.expected_geometry_revision,
        drop_region_box_ids=payload.drop_region_box_ids,
    )
    return _written(result)


@router.post(
    '/crops/{crop_id}/geometry/undo',
    response_model=None,
    responses={200: {'model': GeometryWritten}, **_ERRORS},
    tags=['Crops'],
)
async def undo_crop_geometry(crop_id: str, payload: GeometryUndoRequest) -> dict[str, Any]:
    """Put the box back to what it was before the newest edit that is not already undone.
    `expected_geometry_revision` is the revision the editor holds; a newer one is
    `409 geometry_conflict` carrying the current item, so nobody's move is undone unseen.
    `409 nothing_to_undo` when none is left; an undo is a withdraw, never undone itself. `409
    regions_changed` when the edit dropped region boxes and a region write came since."""
    result = await undo_geometry(crop_id, expected_revision=payload.expected_geometry_revision)
    return _written(result)
