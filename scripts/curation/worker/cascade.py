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

# ruff: noqa: E402
from typing import TYPE_CHECKING, Any

from src.clients import photo_path
from src.clients.storage.roots import RootNotConfiguredError
from src.config.project_context import current_project_id
from src.core.logging import get_logger
from src.db.repos.region_results import PendingRegionItem, pending_region_items
from src.db.session import async_session_factory, project_tx
from src.services.detection.cascade_detect.candidate import RegionCandidate
from src.services.detection.profile_registry import get_active_region_profile


logger = get_logger('curation_worker')


from scripts.curation.worker.state import _ItemTask
from scripts.curation.worker.verify_policy import project_region_verify


if TYPE_CHECKING:
    from scripts.curation.worker.client import SegmenterClient
    from scripts.curation.worker.region_cuts import ItemCuts


def _photo_path(item: PendingRegionItem) -> str:
    """The stored photo's absolute path, or ``''`` for a key no root serves: the stage reports
    that photo as unreadable, as it always did for a path it cannot read."""
    try:
        return str(photo_path.key_path(item.storage_key))
    except (photo_path.UnservablePathError, RootNotConfiguredError) as exc:
        logger.warning('region_photo_unservable', crop_id=item.crop_id, error=str(exc))
        return ''


def _task(item: PendingRegionItem, policy_verify: str, project: Any) -> _ItemTask:
    # Holdout items are fetched too: region detection is unconditional, the holdout guards only
    # the class question (``pipeline._should_classify``).
    return _ItemTask(
        crop_id=item.crop_id,
        image_id=item.image_id,
        image_path=_photo_path(item),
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


def _source_to_crop(
    region_in_source: tuple[float, float, float, float],
    item_in_source: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Inverse of :func:`crop_norm_to_source_norm` — needed to verify a
    primary-detector region that was already projected into source
    coordinates.

    Used only for pending-verification crops where the upstream ingest
    wrote the region bbox in source frame; the VLM needs a tight region
    JPEG, which we can only carve from the item crop.
    """
    vx1, vy1, vx2, vy2 = item_in_source
    vw = max(vx2 - vx1, 1e-6)
    vh = max(vy2 - vy1, 1e-6)
    sx1, sy1, sx2, sy2 = region_in_source
    return (
        max(0.0, min(1.0, (sx1 - vx1) / vw)),
        max(0.0, min(1.0, (sy1 - vy1) / vh)),
        max(0.0, min(1.0, (sx2 - vx1) / vw)),
        max(0.0, min(1.0, (sy2 - vy1) / vh)),
    )


# Sub-crop margin around an OCR text hint before re-running the
# secondary segmenter. The segmenter works better with a tighter view
# of the text-bearing region than with the full item crop. 1.8x bounds
# the neighborhood so the region keeps some context (mounting bracket,
# body-color edge) which the grounding model uses to disambiguate
# badges from the real region of interest.
_TEXT_HINT_SUBCROP_MARGIN = 1.8


def _expand_bbox(
    bbox_in_crop: tuple[float, float, float, float], margin: float
) -> tuple[float, float, float, float]:
    """Return an axis-aligned expansion of ``bbox_in_crop`` by ``margin``.

    ``margin=1.8`` means the resulting box is 1.8x the original size,
    centered on the same point, clipped to ``[0, 1]``.
    """
    x1, y1, x2, y2 = bbox_in_crop
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    hw = (x2 - x1) * 0.5 * margin
    hh = (y2 - y1) * 0.5 * margin
    return (
        max(0.0, cx - hw),
        max(0.0, cy - hh),
        min(1.0, cx + hw),
        min(1.0, cy + hh),
    )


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
    sub_box = _expand_bbox(hint_in_crop, _TEXT_HINT_SUBCROP_MARGIN)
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
