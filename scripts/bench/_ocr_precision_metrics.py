"""Scene-text metrics of the OCR precision study: pure functions, no GPU, no files (``ocr_precision_accuracy.py`` uses them).

Docs read (the protocols the numbers follow):

* Detection: ICDAR 2015 Robust Reading, Challenge 4 Task 4.1 (Karatzas et al., 2015): a detection is correct when its
  intersection over union (IoU) with a not yet matched ground-truth region is at least 0.5; a detection that falls on
  a "do not care" region (here the illegible and non-English COCO-Text annotations) is neither correct nor wrong; precision
  = correct / counted detections, recall = correct / care regions, hmean = their harmonic mean. Matching is greedy over
  detections in descending score, each taking the free region of highest IoU (the COCO-style order; ICDAR's own tool walks
  the ground truth instead, the two differ only when two detections compete for one region). COCO-Text (Veit et al.,
  2016): ``legibility`` and ``language`` fields.
* Recognition: word accuracy and character error rate on word crops as scene-text recognition papers report them
  (Baek et al., "What Is Wrong With Scene Text Recognition Model Comparisons?", ICCV 2019): case-insensitive, letters and
  digits only (every other character is dropped before comparing). CER is corpus level, the summed Levenshtein edits over the
  summed reference characters.
* End to end: a line is correct when it is a correct detection of a ground-truth line (IoU >= 0.5) and its text equals the
  line's text under the same normalisation; word accuracy counts a ground-truth word as read when a detection covering at
  least half of the word's box has the normalised word as one of its whitespace-separated tokens.
* Bar: MLPerf Inference's accuracy rule for a reduced precision keeps at least 99 % of the FP32 reference score (``ratio``).
* Paired bootstrap (Efron and Tibshirani, 1993) for the confidence interval of a difference of two arms on the same items.
"""

from __future__ import annotations

import random
import re
from collections.abc import Mapping, Sequence
from typing import Any

import cv2
import numpy as np


Quad = Sequence[Sequence[float]]

IOU_MIN = 0.5
MLPERF_RATIO = 0.99
BOOTSTRAP_RESAMPLES = 2000


def normalised(text: str) -> str:
    """Case-insensitive, letters and digits only (every other character, spaces included, dropped)."""
    return re.sub(r'[\W_]+', '', text).casefold()


def levenshtein(a: str, b: str) -> int:
    """Edit distance (insert, delete, substitute, each 1)."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        row = [i]
        for j, cb in enumerate(b, 1):
            row.append(min(previous[j] + 1, row[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = row
    return previous[-1]


def recognition(preds: Sequence[str], truths: Sequence[str]) -> dict[str, Any]:
    """Word accuracy and corpus CER over word crops, with each crop's verdict for paired tests."""
    if len(preds) != len(truths):
        raise ValueError(f'{len(preds)} readings for {len(truths)} truths')
    correct, edits, chars = [], 0, 0
    for pred, truth in zip(preds, truths, strict=True):
        p, t = normalised(pred), normalised(truth)
        correct.append(p == t)
        edits += levenshtein(p, t)
        chars += len(t)
    return {
        'n': len(truths),
        'word_acc': sum(correct) / max(len(correct), 1),
        'cer': edits / max(chars, 1),
        'correct': correct,
    }


def _area(quad: Quad) -> float:
    return float(cv2.contourArea(np.asarray(quad, np.float32)))


def _intersection(a: Quad, b: Quad) -> float:
    inter, _ = cv2.intersectConvexConvex(np.asarray(a, np.float32), np.asarray(b, np.float32))
    return float(inter)


def quad_iou(a: Quad, b: Quad) -> float:
    """IoU of two convex quadrilaterals (a detection's corners and a box as four corners)."""
    inter = _intersection(a, b)
    union = _area(a) + _area(b) - inter
    return inter / union if union > 0 else 0.0


def box_quad(box: Sequence[float]) -> list[list[float]]:
    x1, y1, x2, y2 = box
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def match_detections(
    dets: Sequence[Mapping[str, Any]],
    gts: Sequence[Quad],
    dont_care: Sequence[Quad],
    iou_min: float = IOU_MIN,
) -> dict[str, Any]:
    """Match one photo's detections to its regions (ICDAR 2015 rule, see the module docstring).

    Returns ``matched`` ({detection index: region index}), ``ignored`` (detections on a do-not-care region, left
    uncounted) and the detections' count.
    """
    order = sorted(range(len(dets)), key=lambda i: -float(dets[i].get('score', 0.0)))
    free = set(range(len(gts)))
    matched: dict[int, int] = {}
    ignored: set[int] = set()
    for i in order:
        quad = dets[i]['quad']
        best, best_iou = None, iou_min
        for j in free:
            iou = quad_iou(quad, gts[j])
            if iou >= best_iou:
                best, best_iou = j, iou
        if best is not None:
            matched[i] = best
            free.discard(best)
            continue
        area = _area(quad)
        if area > 0 and any(_intersection(quad, d) / area > iou_min for d in dont_care):
            ignored.add(i)
    return {'matched': matched, 'ignored': ignored, 'n_dets': len(dets)}


def prf(correct: int, counted: int, regions: int) -> dict[str, float]:
    p = correct / counted if counted else 0.0
    r = correct / regions if regions else 0.0
    return {'precision': p, 'recall': r, 'hmean': 2 * p * r / (p + r) if p + r else 0.0}


def word_read(
    word_box: Sequence[float],
    word_text: str,
    dets: Sequence[Mapping[str, Any]],
    texts: Sequence[str],
) -> bool:
    """Whether a detection covering at least half of the word's box reads it as one whitespace token."""
    want = normalised(word_text)
    quad = box_quad(word_box)
    area = _area(quad)
    if not want or area <= 0:
        return False
    for det, text in zip(dets, texts, strict=True):
        if _intersection(det['quad'], quad) / area < IOU_MIN:
            continue
        if want in {normalised(token) for token in text.split()}:
            return True
    return False


def ratio_to(reference: float, score: float, lower_is_better: bool = False) -> float:
    """The score as a share of the reference. For an error rate (``lower_is_better``) the share is the reference's error
    over the score's, the stricter reading of the bar (an error rate of 1 % that rises to 1.2 % keeps 83 %, where
    ``1 - rate`` would show 99.8 %)."""
    if lower_is_better:
        return reference / score if score else 1.0
    return score / reference if reference else 0.0


def meets_bar(ratio: float) -> bool:
    return ratio >= MLPERF_RATIO


def paired_bootstrap(
    a: Sequence[bool], b: Sequence[bool], resamples: int = BOOTSTRAP_RESAMPLES, seed: int = 0
) -> dict[str, float]:
    """Mean of ``b - a`` over the same items and its 95 % percentile interval, plus the flips each way."""
    if len(a) != len(b):
        raise ValueError('arms differ in length')
    diffs = [int(y) - int(x) for x, y in zip(a, b, strict=True)]
    n = len(diffs)
    rng = random.Random(seed)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    return {
        'diff': sum(diffs) / max(n, 1),
        'low': means[int(0.025 * resamples)],
        'high': means[int(0.975 * resamples) - 1],
        'lost': sum(d < 0 for d in diffs),
        'gained': sum(d > 0 for d in diffs),
    }
