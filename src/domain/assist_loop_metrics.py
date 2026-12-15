"""Rates of an assist loop, computed from its counts and the people's answers (pure).

``items_labeled`` is what the loop wrote, propagated plus the sampled items the VLM answered. The
review numbers (research plan 09e section 7.3) come from the rows of ``assist_loop_reviews``,
summed by one statement (:func:`~src.db.repos.assist_loop_reviews.metric_sums`) and read here:

* ``precision_vs_human``: of the blind-audit labels a person named a class for (or said no class
  fits), the share where the person named the machine's class, with its Wilson interval
  (:func:`~src.domain.audit_math.wilson_interval`). Only the blind audit measures it: a verify answer
  saw the machine's class.
* ``review_minutes_per_100_labels``: ``100 x`` the minutes people spent per label produced, where a
  decision counts its ``active_ms`` at most :data:`ACTIVE_CAP_MS` and, when the client measured none,
  the time between serving and deciding.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from src.domain.audit_math import wilson_interval


ACTIVE_CAP_MS: Final = 120_000
"""A decision counts at most two minutes: a person who walked away did not review that long."""
_MS_PER_MINUTE: Final = 60_000


@dataclass(frozen=True)
class ReviewSums:
    """What the review rows add up to (one statement over ``assist_loop_reviews``)."""

    reviewed_items: int = 0
    counted_ms: int = 0
    """Sum over decisions of ``min(active_ms, ACTIVE_CAP_MS)``, with the serve-to-decision time
    standing in for a missing ``active_ms``."""
    blind_answered: int = 0
    """Blind-audit decisions that took a position: a class named, or none fits."""
    blind_agreed: int = 0
    """Of those, the ones where the person named the machine's class."""


@dataclass(frozen=True)
class Precision:
    n: int
    agreed: int
    estimate: float
    wilson_low: float
    wilson_high: float


@dataclass(frozen=True)
class LoopMetrics:
    items_labeled: int
    labels_per_hour: float | None
    vlm_crops_per_labeled_item: float | None
    audit_agreement: float | None
    precision_vs_human: Precision | None = None
    review_minutes_per_100_labels: float | None = None
    reviewed_items: int = 0


def precision_vs_human(sums: ReviewSums) -> Precision | None:
    """The blind-audit precision, or ``None`` while no blind-audit answer took a position."""
    if sums.blind_answered <= 0:
        return None
    low, high = wilson_interval(sums.blind_agreed, sums.blind_answered)
    return Precision(
        n=sums.blind_answered,
        agreed=sums.blind_agreed,
        estimate=round(sums.blind_agreed / sums.blind_answered, 4),
        wilson_low=round(low, 4),
        wilson_high=round(high, 4),
    )


def review_minutes_per_100_labels(sums: ReviewSums, labels: int) -> float | None:
    """Minutes of review per 100 labels the loop produced; ``None`` with no label or no review."""
    if labels <= 0 or sums.reviewed_items <= 0:
        return None
    return round(100 * sums.counted_ms / _MS_PER_MINUTE / labels, 2)


def loop_metrics(
    *,
    items_propagated: int,
    items_direct: int,
    crops_spent: int,
    wall_s: float,
    audit_sampled: int,
    audit_agreed: int,
    review: ReviewSums | None = None,
) -> LoopMetrics:
    labeled = items_propagated + items_direct
    sums = review or ReviewSums()
    return LoopMetrics(
        items_labeled=labeled,
        labels_per_hour=round(labeled * 3600 / wall_s, 2) if wall_s > 0 else None,
        vlm_crops_per_labeled_item=round(crops_spent / labeled, 4) if labeled else None,
        audit_agreement=round(audit_agreed / audit_sampled, 4) if audit_sampled else None,
        precision_vs_human=precision_vs_human(sums),
        review_minutes_per_100_labels=review_minutes_per_100_labels(sums, labeled),
        reviewed_items=sums.reviewed_items,
    )


__all__ = [
    'ACTIVE_CAP_MS',
    'LoopMetrics',
    'Precision',
    'ReviewSums',
    'loop_metrics',
    'precision_vs_human',
    'review_minutes_per_100_labels',
]
