"""Curation router sub-module: multi-box region-box list edit routes.

``PUT /crops/{id}/regions`` (+ the batch form), ``PATCH /crops/{id}/regions/{box_id}`` and
``POST /regions/batch_box_state``. These are the only human routes that write box geometry or
per-box state. Each validates its request and calls one function of
:mod:`src.services.curation.region_writes`, which writes the person's act as claims.
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import HTTPException
from pydantic import BaseModel, Field

from src.config.region_state import RegionStatus
from src.domain.region_boxes import RegionBoxWriteError
from src.routers.curation._common import RegionProfileDep, router
from src.routers.curation._error_models import REGION_PROFILE_RESPONSES
from src.routers.curation._region_write_models import (
    RegionBatchWriteResponse,
    RegionBoxPatchResponse,
    RegionItemWriteResponse,
)
from src.services.curation.region_box_edits import (
    batch_state_builder,
    patch_builder,
    put_builder,
    validate_box_state,
)
from src.services.curation.region_writes import BatchWrite, write_batch, write_one
from src.services.embedding_spaces.readers import max_boxes_per_write


class BoxWriteElement(BaseModel):
    """One element of a ``PUT /crops/{crop_id}/regions`` boxes list.

    ``box_id: None`` (or omitted) is a new box; a stored box referenced by
    ``box_id`` alone (no other keys) is left untouched (sibling-preserving,
    any_domain_plan.md §7.7)."""

    model_config = {'extra': 'forbid', 'hide_input_in_errors': True}

    box_id: str | None = None
    bbox_norm: list[float] | None = None
    state: str | None = None
    text: str | None = None


class ItemRegionsRequest(BaseModel):
    """Body for ``PUT /crops/{crop_id}/regions``."""

    model_config = {'extra': 'forbid', 'hide_input_in_errors': True}

    boxes: list[BoxWriteElement] = Field(default_factory=list)
    frame: Literal['source', 'parent'] = 'source'
    region_status: str | None = None
    region_label_source: str = 'human'
    expected_region_revision: int | None = None


class ItemBatchRegionsRequest(BaseModel):
    """Body for ``PUT /crops/batch_regions``."""

    model_config = {'extra': 'forbid', 'hide_input_in_errors': True}

    crop_ids: list[str]
    boxes: list[BoxWriteElement] = Field(default_factory=list)
    region_status: str | None = None
    region_label_source: str = 'human'

    def model_post_init(self, _context: Any) -> None:
        for b in self.boxes:
            if b.box_id is not None:
                raise HTTPException(
                    status_code=422,
                    detail={'error': 'box_id_in_batch', 'message': 'ids are per item'},
                )


class BoxPatchRequest(BaseModel):
    """Body for ``PATCH /crops/{crop_id}/regions/{box_id}``."""

    model_config = {'extra': 'forbid', 'hide_input_in_errors': True}

    state: str | None = None
    text: str | None = None
    region_label_source: str = 'human'
    expected_region_revision: int | None = None


class BatchBoxStateTarget(BaseModel):
    model_config = {'extra': 'forbid'}

    crop_id: str
    box_id: str


class BatchBoxStateRequest(BaseModel):
    """Body for ``POST /regions/batch_box_state``."""

    model_config = {'extra': 'forbid'}

    targets: list[BatchBoxStateTarget]
    state: str
    region_label_source: str = 'human'
    expected_region_revisions: dict[str, int] | None = None


def _check_text_allowed(elements: list[Any], profile: Any) -> None:
    """422 ``region_text_disabled`` when any element sets ``text`` on a
    profile that doesn't read text (moved off ``region_meta``)."""
    if profile.reads_text:
        return
    if any(getattr(e, 'text', None) is not None for e in elements):
        raise HTTPException(
            status_code=422,
            detail={
                'error': 'region_text_disabled',
                'message': 'the active region profile does not read text; omit `text`',
            },
        )


def _check_box_states(route: str, elements: list[Any]) -> None:
    """422 ``region_box_edits.validate_box_state`` per element instead
    of only serving ``BOX_STATE_ROUTES`` on ``GET .../regions/statuses``
    without ever enforcing it on write."""
    for e in elements:
        try:
            validate_box_state(route, getattr(e, 'state', None))
        except RegionBoxWriteError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc


async def _too_many_boxes_check(n_boxes: int) -> None:
    limit = await max_boxes_per_write()
    if n_boxes > limit:
        raise HTTPException(
            status_code=422,
            detail={
                'error': 'too_many_boxes',
                'message': f'{n_boxes} boxes in one write; the limit is {limit}',
                'limit': limit,
                'requested': n_boxes,
            },
        )


def _check_put_status(payload: ItemRegionsRequest | ItemBatchRegionsRequest) -> None:
    """``region_status: no_region_visible`` with boxes is contradictory."""
    if payload.region_status == RegionStatus.NO_REGION_VISIBLE.value and payload.boxes:
        raise HTTPException(
            status_code=422,
            detail={
                'error': 'validation_failed',
                'message': 'region_status no_region_visible cannot carry boxes',
            },
        )


@router.put(
    '/crops/{crop_id}/regions',
    response_model=None,
    responses={**REGION_PROFILE_RESPONSES, 200: {'model': RegionItemWriteResponse}},
)
async def set_crop_regions(
    crop_id: str, payload: ItemRegionsRequest, profile: RegionProfileDep
) -> dict[str, Any]:
    """Set the full per-item box list.

    The full list, in display order; omitting a stored box deletes it.
    An element is ``{box_id}`` alone for an untouched box, ``{box_id,
    bbox_norm}`` for a moved box (keeps state; a moved box is human
    geometry, an unmoved one a confirmation), ``{box_id, state}`` /
    ``{box_id, bbox_norm, state}`` to change state too, and ``{box_id:
    null, bbox_norm, state?}`` for a new box (default ``accepted``).
    ``frame: "parent"`` projects into the source frame
    server-side. Optional ``region_status`` applies a
    whole-set status to the built list in the same write;
    an empty list is the human "no region visible".
    A stale ``expected_region_revision`` is 409 ``region_conflict``.
    Over ``region_profile.limits.max_boxes_per_write`` is 422
    ``too_many_boxes``. A ``text`` element on a text-free profile is 422
    ``region_text_disabled``. An out-of-range or degenerate ``bbox_norm``
    is 422.
    """
    await _too_many_boxes_check(len(payload.boxes))
    _check_text_allowed(payload.boxes, profile)
    _check_box_states('PUT /crops/{crop_id}/regions', payload.boxes)
    _check_put_status(payload)
    requested = [b.model_dump() for b in payload.boxes]
    done = await write_one(
        crop_id,
        kind='region_edit',
        writer='human:set_crop_regions',
        params={'selected': 1, 'boxes': len(requested)},
        make=lambda op_id: put_builder(
            requested,
            frame=payload.frame,
            whole_set_status=payload.region_status,
            expected_revision=payload.expected_region_revision,
            op_id=op_id,
        ),
    )
    return {'crop_id': crop_id, 'item': done.item, 'vector_refresh': done.vector_refresh}


@router.put(
    '/crops/batch_regions',
    response_model=None,
    responses={**REGION_PROFILE_RESPONSES, 200: {'model': RegionBatchWriteResponse}},
)
async def batch_set_crop_regions(
    payload: ItemBatchRegionsRequest, profile: RegionProfileDep
) -> dict[str, Any]:
    """Replace each crop's box list with the same **new** boxes
    (typically ``boxes: []`` = "none visible"). Every element must
    have ``box_id: null`` (422 ``box_id_in_batch``): ids are per item. A
    ``text`` element on a text-free profile is 422 ``region_text_disabled``.
    """
    # Validate BEFORE the empty-`crop_ids` early return: an invalid payload
    # must still 422 even when it would touch nothing.
    await _too_many_boxes_check(len(payload.boxes))
    _check_text_allowed(payload.boxes, profile)
    _check_box_states('PUT /crops/batch_regions', payload.boxes)
    _check_put_status(payload)
    if not payload.crop_ids:
        return BatchWrite().as_response()
    requested = [b.model_dump() for b in payload.boxes]
    done = await write_batch(
        payload.crop_ids,
        kind='region_edit',
        writer='human:batch_set_crop_regions',
        params={'selected': len(payload.crop_ids), 'boxes': len(requested)},
        make=lambda op_id: put_builder(
            requested,
            frame='source',
            whole_set_status=payload.region_status,
            expected_revision=None,
            op_id=op_id,
        ),
    )
    return done.as_response()


@router.patch(
    '/crops/{crop_id}/regions/{box_id}',
    response_model=None,
    responses={**REGION_PROFILE_RESPONSES, 200: {'model': RegionBoxPatchResponse}},
)
async def patch_crop_region_box(
    crop_id: str, box_id: str, payload: BoxPatchRequest, profile: RegionProfileDep
) -> dict[str, Any]:
    """Per-box state/text patch -- the review panel's per-box
    accept/reject action. Every other box in the item's list is left
    untouched (per-box states persist independently). ``text`` on a
    text-free profile is 422 ``region_text_disabled``."""
    if payload.state is None and payload.text is None:
        raise HTTPException(status_code=400, detail='at least one of state, text is required')
    _check_text_allowed([payload], profile)
    _check_box_states('PATCH /crops/{crop_id}/regions/{box_id}', [payload])
    done = await write_one(
        crop_id,
        kind='region_edit',
        writer='human:patch_crop_region_box',
        params={'selected': 1, 'box_id': box_id},
        make=lambda op_id: patch_builder(
            box_id,
            state=payload.state,
            text=payload.text,
            expected_revision=payload.expected_region_revision,
            op_id=op_id,
        ),
    )
    return {
        'crop_id': crop_id,
        'box_id': box_id,
        'item': done.item,
        'vector_refresh': done.vector_refresh,
    }


@router.post(
    '/regions/batch_box_state',
    response_model=None,
    responses={**REGION_PROFILE_RESPONSES, 200: {'model': RegionBatchWriteResponse}},
)
async def batch_set_region_box_state(
    payload: BatchBoxStateRequest, _profile: RegionProfileDep
) -> dict[str, Any]:
    """One state on many boxes across items (region-gallery triage).
    Flips only the named box on each targeted item -- never its
    siblings (contrast ``POST /regions/batch_status``, which flips every
    box of each item). ``items`` are rows: the post-write wire item once
    per targeted box, with that box as ``region_box_id``."""
    try:
        validate_box_state('POST /regions/batch_box_state', payload.state)
    except RegionBoxWriteError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not payload.targets:
        return BatchWrite().as_response()
    by_crop: dict[str, list[str]] = {}
    for t in payload.targets:
        by_crop.setdefault(t.crop_id, []).append(t.box_id)
    done = await write_batch(
        list(by_crop),
        kind='region_edit',
        writer='human:batch_set_region_box_state',
        params={'selected': len(by_crop), 'state': payload.state},
        make=lambda op_id: batch_state_builder(
            by_crop,
            payload.state,
            expected_revisions=payload.expected_region_revisions or {},
            op_id=op_id,
        ),
        box_ids_by_crop=by_crop,
    )
    return done.as_response()
