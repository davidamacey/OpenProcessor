"""Cross-source merge rules of a combine (projects plan section 6): what happens to the boxes of
a duplicate photo (the same content, found by its SHA-256).

Pure and shared: the preview counts what :func:`decide_merges` would do and
the executor does it, so the two cannot drift.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from src.domain.fold_locks import is_human_marker
from src.domain.ingest_class_sources import LABEL_IMPORT_CLASS_SOURCE
from src.services.detection.geometry import iou


if TYPE_CHECKING:
    from collections.abc import Sequence

UNCLASSED_RANK = 9


def trust_rank(item: dict[str, object]) -> int:
    """Lower is more trusted: human (0) > import (1) > vlm (2) > model (3).
    An item with no class has no label to trust."""
    if item.get('class_id') is None and not item.get('class_name'):
        return UNCLASSED_RANK
    markers = (item.get('label_source'), item.get('class_source'))
    if any(is_human_marker(m) for m in markers):
        return 0
    if any(m in ('import', LABEL_IMPORT_CLASS_SOURCE) for m in markers):
        return 1
    if any('vlm' in str(m).lower() for m in markers if m):
        return 2
    return 3


@dataclass(frozen=True)
class Probe:
    """One box as the merge rules see it."""

    bbox: tuple[float, float, float, float]
    target_class: str | None
    rank: int


MergeKind = Literal['union', 'merge', 'conflict']


@dataclass(frozen=True)
class MergeDecision:
    incoming: int
    kind: MergeKind
    existing: int | None = None
    take_incoming_label: bool = False
    """``merge`` only: the incoming label is the more trusted one."""


def decide_merges(
    existing: Sequence[Probe], incoming: Sequence[Probe], *, iou_min: float
) -> list[MergeDecision]:
    """One decision per incoming box, in order. A box matches the unclaimed
    existing box with the highest IoU >= ``iou_min`` (ties: lowest index).

    - no match -> ``union`` (the box is added);
    - same target class (or either has none) -> ``merge``, keeping the more
      trusted label (ties keep the existing, i.e. the higher-priority source);
    - a different class -> ``conflict``: the existing (priority) label stays
      and the pair is flagged for review.
    """
    claimed: set[int] = set()
    out: list[MergeDecision] = []
    for i, box in enumerate(incoming):
        best, best_iou = None, 0.0
        for j, other in enumerate(existing):
            if j in claimed:
                continue
            score = iou(other.bbox, box.bbox)
            if score >= iou_min and score > best_iou:
                best, best_iou = j, score
        if best is None:
            out.append(MergeDecision(i, 'union'))
            continue
        claimed.add(best)
        other = existing[best]
        if (
            box.target_class is None
            or other.target_class is None
            or box.target_class == other.target_class
        ):
            out.append(MergeDecision(i, 'merge', best, take_incoming_label=box.rank < other.rank))
        else:
            out.append(MergeDecision(i, 'conflict', best))
    return out


__all__ = [
    'UNCLASSED_RANK',
    'MergeDecision',
    'Probe',
    'decide_merges',
    'trust_rank',
]
