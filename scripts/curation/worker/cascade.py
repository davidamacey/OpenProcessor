"""Auto-split sub-module of the curation detection worker.

See ``scripts/curation/worker/__main__.py`` for the entry point and
the ``scripts/curation/worker/`` package for the rest of the split.

The old single-candidate cascade (``_process_crop`` + its
``combined._run_combined_cohort_path`` cohort routing) has been deleted
-- ``runner.py``'s streaming pipeline is the only production cascade
(it had zero production callers). This module now only keeps the
pending-fetch query and the crop/geometry helpers ``runner.py`` still calls.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from scripts.curation.worker.state import _ItemTask
from scripts.curation.worker.verify_policy import project_region_verify
from src.config.project_context import current_project_id
from src.db.repos.region_results import PendingRegionItem, pending_region_items
from src.db.session import async_session_factory, project_tx
from src.domain.region_boxes import expand_box
from src.services.detection.cascade_detect.candidate import RegionCandidate
from src.services.detection.profile_registry import get_active_region_profile


if TYPE_CHECKING:
    from scripts.curation.worker.client import SegmenterClient
    from src.services.curation.item_cuts import ItemCuts


def _task(item: PendingRegionItem, policy_verify: str, project: Any) -> _ItemTask:
    # Holdout items are fetched too: region detection is unconditional, the holdout guards only
    # the class question (``pipeline._should_classify``).
    return _ItemTask(
        crop_id=item.crop_id,
        image_id=item.image_id,
        storage_key=item.storage_key,
        item_bbox_norm=item.bbox,
        region_status=item.status,
        class_name=item.class_name or '',
        proposal_name=item.proposal_name or '',
        class_source=item.class_source or '',
        class_confidence=item.class_confidence or 0.0,
        class_validated=item.class_validated,
        test_holdout=item.holdout,
        stored_boxes=list(item.boxes),
        region_revision=item.region_revision,
        region_box_seq=item.box_seq,
        region_run_verify=item.run_verify,
        policy_verify=policy_verify,
        project=project,
    )


async def _fetch_pending(
    *,
    batch_size: int,
    exclude_ids: list[str] | None = None,
    project: Any = None,
) -> list[_ItemTask]:
    """Up to ``batch_size`` items of the bound project the region stage owes a pass, in key order,
    the in-flight crops (``exclude_ids``) left out; items outside the active profile's
    ``parent_classes`` are not fetched. One read of the record
    (:func:`~src.db.repos.region_results.pending_region_items`); the session closes before the
    policy is read."""
    profile = get_active_region_profile()
    parents = profile.parent_classes if profile is not None else ()
    project_id = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project_id):
        items = await pending_region_items(
            session,
            project_id,
            limit=batch_size,
            busy=exclude_ids or (),
            parent_classes=sorted(parents),
        )
    policy_verify = await project_region_verify() if items else 'vlm'
    return [_task(item, policy_verify, project) for item in items]


# fetch_pending_multi_project lives in fairness.py (700 LOC ceiling).


# =============================================================================
# Per-crop pipeline
# =============================================================================


# Sub-crop margin around an OCR text hint before re-running the
# secondary segmenter. The segmenter works better with a tighter view
# of the text-bearing region than with the full item crop. 1.8x bounds
# the neighborhood so the region keeps some context (mounting bracket,
# body-color edge) which the grounding model uses to disambiguate
# badges from the real region of interest.
_TEXT_HINT_SUBCROP_MARGIN = 1.8


def _project_subcrop_box_to_parent(
    box_in_sub: tuple[float, float, float, float],
    sub_in_parent: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Project a sub-crop-frame bbox back into its parent-crop frame."""
    sx1, sy1, sx2, sy2 = sub_in_parent
    sw = max(sx2 - sx1, 1e-6)
    sh = max(sy2 - sy1, 1e-6)
    bx1, by1, bx2, by2 = box_in_sub
    return (
        max(0.0, min(1.0, sx1 + bx1 * sw)),
        max(0.0, min(1.0, sy1 + by1 * sh)),
        max(0.0, min(1.0, sx1 + bx2 * sw)),
        max(0.0, min(1.0, sy1 + by2 * sh)),
    )


async def _resegment_from_text_hint(
    cuts: ItemCuts,
    hint_in_crop: tuple[float, float, float, float],
    segmenter: SegmenterClient,
) -> tuple[RegionCandidate | None, tuple[float, float, float, float]]:
    """Run the secondary segmenter on a tight sub-crop around an OCR text hint.

    Returns ``(candidate_in_parent_crop, sub_in_parent)``. The candidate
    is projected back to the parent-crop frame so the rest of the worker
    treats it identically to a global hit. ``sub_in_parent`` is
    surfaced for trace logging.
    """
    sub_box = expand_box(hint_in_crop, _TEXT_HINT_SUBCROP_MARGIN)
    await cuts.load([sub_box])
    sub_jpeg = cuts.jpeg(sub_box)
    if sub_jpeg is None:
        return None, sub_box
    sub_cand = await segmenter.segment(sub_jpeg)
    if sub_cand is None:
        return None, sub_box
    projected = _project_subcrop_box_to_parent(sub_cand.bbox_norm, sub_box)
    return (
        RegionCandidate(bbox_norm=projected, score=sub_cand.score, source=sub_cand.source),
        sub_box,
    )


# =============================================================================
# Bulk write
# =============================================================================
