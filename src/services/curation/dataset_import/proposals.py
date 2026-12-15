"""Machine proposals during an import (``parents:
detect``): merge the primary detector's boxes (the engine's answer for the stored file, see
:func:`~src.services.curation.engine_detect.detect_file`) into the image's items through
:func:`~src.services.curation.proposal_merge.merge_item_proposals`.

A proposal never overwrites an imported or human label: one that overlaps a
locked item is noted on it (an ``item_notes`` row of kind ``proposal``, written by
:mod:`~src.services.curation.dataset_import.record_write`), the rest become new
unvalidated machine items.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.domain.region_boxes import Box4, box4
from src.services.curation.proposal_merge import (
    ExistingItem,
    MergePlan,
    Proposal,
    merge_item_proposals,
)
from src.services.curation.region_scope import in_parent_classes
from src.services.detection.geometry import bbox_norm as bbox_norm_of


if TYPE_CHECKING:
    from src.services.curation.dataset_import.context import ImportContext
    from src.services.curation.item_doc import DetectedItem


def detection_bbox_norm(item: DetectedItem, width: int, height: int) -> Box4:
    return box4(bbox_norm_of(item.bbox_pixel, width, height))


def parent_detections(ctx: ImportContext, detections: list[DetectedItem]) -> list[DetectedItem]:
    """Detections in the profile's parent scope (any class when it names none)."""
    parent_classes = ctx.profile.parent_classes if ctx.profile else ()
    return [
        d
        for d in detections
        if in_parent_classes(parent_classes, class_name=d.class_name, proposal_name=d.proposal_name)
    ]


def to_proposals(detections: list[DetectedItem], width: int, height: int) -> list[Proposal]:
    return [
        Proposal(
            bbox_norm=detection_bbox_norm(d, width, height),
            class_id=d.class_id,
            class_name=d.class_name or d.proposal_name,
            score=d.score,
            box_detector=d.box_detector,
            box_detector_version=d.box_detector_version,
        )
        for d in detections
    ]


def existing_items(docs: list[dict[str, Any]]) -> list[ExistingItem]:
    return [
        ExistingItem(
            crop_id=str(d['crop_id']),
            bbox_norm=tuple(d.get('bbox_norm') or (0.0, 0.0, 0.0, 0.0)),
            class_name=d.get('class_name'),
            locked=bool(d.get('locked')),
            detector_bbox_norm=(
                tuple(d['detector_bbox_norm']) if d.get('detector_bbox_norm') else None
            ),
            box_detector=d.get('box_detector'),
            box_detector_version=d.get('box_detector_version'),
        )
        for d in docs
        if d.get('crop_id')
    ]


def plan_proposals(
    docs: list[dict[str, Any]],
    detections: list[DetectedItem],
    *,
    width: int,
    height: int,
    on_negative_frame: bool,
) -> tuple[MergePlan, list[DetectedItem]]:
    """The merge plan, plus the detections behind ``plan.created`` (same
    order): the items to create."""
    proposals = to_proposals(detections, width, height)
    by_proposal = {id(p): d for p, d in zip(proposals, detections, strict=True)}
    plan = merge_item_proposals(
        existing_items(docs), proposals, on_negative_frame=on_negative_frame
    )
    return plan, [by_proposal[id(p)] for p in plan.created]


__all__ = [
    'detection_bbox_norm',
    'existing_items',
    'parent_detections',
    'plan_proposals',
    'to_proposals',
]
