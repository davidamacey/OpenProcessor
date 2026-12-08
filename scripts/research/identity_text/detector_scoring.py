"""Scoring of the shippable plate detector (run R-DET): IoU match, floor fit, corrected precision.

Pure functions (offline tests in ``tests/research_scripts/test_plate_detector.py``); the registered protocol is in
``docs/research/identity_text_detector_eval.md``. Intervals come from ``score.wilson``.

A prediction is matched greedily by descending confidence to the unmatched truth box it overlaps best (IoU at least
0.5). Matching a truth box that is too small to read marks the prediction ``ignored``. Because matching goes from the
top, the outcomes at any confidence floor are exactly the prefix of the outcomes at the lowest confidence, so one
matching pass scores every floor.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from scripts.research.identity_text import score


if TYPE_CHECKING:
    from collections.abc import Sequence

IOU_THRESHOLD = 0.5
READABLE_PX = 16
DETECTOR_IMGSZ = 640
TARGET_RECALL = 0.90
FALSE_POSITIVE_SAMPLE = 200
SEED = 20261205

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels of the stored image


@dataclass(frozen=True)
class Truth:
    box: Box
    eligible: bool


@dataclass(frozen=True)
class Pred:
    conf: float
    box: Box


@dataclass(frozen=True)
class Outcome:
    conf: float
    kind: str  # 'tp', 'fp' or 'ignored'
    box: Box | None = None  # the predicted box


@dataclass(frozen=True)
class ImageMatch:
    outcomes: list[Outcome]
    n_eligible: int


def iou(a: Box, b: Box) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union


def seen_height(height_px: float, width: int, height: int, imgsz: int = DETECTOR_IMGSZ) -> float:
    """A box height as the detector sees it: the image scaled to ``imgsz`` on its long side, never up."""
    return height_px * min(1.0, imgsz / max(width, height))


def match_image(preds: Sequence[Pred], truths: Sequence[Truth]) -> ImageMatch:
    taken: set[int] = set()
    outcomes: list[Outcome] = []
    for p in sorted(preds, key=lambda x: -x.conf):
        best, best_iou = None, IOU_THRESHOLD
        for i, t in enumerate(truths):
            if i in taken:
                continue
            v = iou(p.box, t.box)
            if v >= best_iou:
                best, best_iou = i, v
        if best is None:
            outcomes.append(Outcome(p.conf, 'fp', p.box))
            continue
        taken.add(best)
        outcomes.append(Outcome(p.conf, 'tp' if truths[best].eligible else 'ignored', p.box))
    return ImageMatch(outcomes, sum(1 for t in truths if t.eligible))


def fit_floor(
    outcomes: Sequence[Outcome], n_eligible: int, target_recall: float = TARGET_RECALL
) -> float | None:
    """The highest floor whose recall is at least the target: the confidence of the k-th best true positive."""
    need = math.ceil(target_recall * n_eligible - 1e-9)
    confs = sorted((o.conf for o in outcomes if o.kind == 'tp'), reverse=True)
    if need < 1 or len(confs) < need:
        return None
    return confs[need - 1]


def _rate(k: int, n: int) -> dict[str, float | int]:
    lo, hi = score.wilson(k, n) if n else (float('nan'), float('nan'))
    return {'k': k, 'n': n, 'rate': k / n if n else float('nan'), 'lo': lo, 'hi': hi}


def score_at(outcomes: Sequence[Outcome], n_eligible: int, floor: float) -> dict[str, Any]:
    tp = sum(1 for o in outcomes if o.kind == 'tp' and o.conf >= floor)
    fp = sum(1 for o in outcomes if o.kind == 'fp' and o.conf >= floor)
    return {
        'floor': floor,
        'tp': tp,
        'fp': fp,
        'fn': n_eligible - tp,
        'recall': _rate(tp, n_eligible),
        'precision': _rate(tp, tp + fp),
    }


def corrected_precision(
    tp: int, fp_total: int, checked: int, confirmed_real: int
) -> dict[str, float]:
    """Precision after the false-positive check: the confirmed-real share of the checked false positives
    is carried over to all of them (the interval carries the Wilson interval of that share)."""
    if confirmed_real > checked:
        raise ValueError('more confirmed than checked false positives')
    total = tp + fp_total
    raw = tp / total if total else float('nan')
    if not fp_total or not checked:
        return {'raw': raw, 'corrected': raw, 'corrected_lo': raw, 'corrected_hi': raw}
    share = confirmed_real / checked
    lo_share, hi_share = score.wilson(confirmed_real, checked)
    return {
        'raw': raw,
        'corrected': (tp + fp_total * share) / total,
        'corrected_lo': (tp + fp_total * lo_share) / total,
        'corrected_hi': (tp + fp_total * hi_share) / total,
    }


def sample_false_positives(
    ids: Sequence[str], limit: int = FALSE_POSITIVE_SAMPLE, seed: int = SEED
) -> list[str]:
    ordered = sorted(ids)
    if len(ordered) <= limit:
        return ordered
    return sorted(random.Random(seed).sample(ordered, limit))


def yolo_boxes(label_text: str, width: int, height: int) -> list[Box]:
    """Pixel boxes of YOLO label lines ``class cx cy w h`` (normalised)."""
    out: list[Box] = []
    for line in label_text.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cx, cy, w, h = (float(v) for v in parts[1:5])
        out.append(
            (
                (cx - w / 2) * width,
                (cy - h / 2) * height,
                (cx + w / 2) * width,
                (cy + h / 2) * height,
            )
        )
    return out
