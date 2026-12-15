"""The quality bars of the Rust segmenter against the frozen Python reference (plan phase S, Gate 2).

Pure functions, no network and no GPU: the runner ``segmenter_gate2.py`` feeds them the reference
file and the candidates the service under test answered.

The bars (``docs/design/v080_rust/01_lane_cards.md``, phase S), fixed before any timing:

- mean matched mask IoU at least 0.98 against the reference;
- set F1 at least 0.97 with detections within 0.02 of the 0.5 cut left out (both figures, with and
  without the exclusion, are reported);
- score mean absolute error at most 0.02 over the matched pairs;
- COCO mask AP within 1.0 of the reference arm. The AP comes from the benchmark harness (pycocotools
  over the COCO annotations), not from this module: it only compares the two numbers.

A candidate is matched to a reference candidate of the same prompt on the same image by box IoU (at
least ``MATCH_BOX_IOU``), best score first. The wire carries polygons, not masks, so the mask IoU is
the IoU of the two polygons rasterized at ``RASTER_SIDE`` pixels; a matched pair with a polygon
missing on either side counts as IoU 0 and is reported.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import numpy as np
from PIL import Image, ImageDraw


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

MATCH_BOX_IOU: Final = 0.5
RASTER_SIDE: Final = 512
SCORE_CUT: Final = 0.5
CUT_BAND: Final = 0.02


@dataclass(frozen=True)
class Bars:
    """The pass marks; the defaults are the card's."""

    mask_iou: float = 0.98
    f1: float = 0.97
    score_mae: float = 0.02
    ap_gap: float = 1.0


@dataclass(frozen=True)
class Cand:
    """One candidate in the image's normalized frame."""

    bbox: tuple[float, float, float, float]
    score: float
    polygon: tuple[tuple[float, float], ...] | None


@dataclass(frozen=True)
class Metrics:
    """What one comparison measured. ``f1`` is over all detections, ``f1_off_cut`` leaves out those
    scoring within ``CUT_BAND`` of ``SCORE_CUT`` on either side of a pair."""

    mean_mask_iou: float
    f1: float
    f1_off_cut: float
    score_mae: float
    matched: int
    reference_total: int
    got_total: int
    missing_polygons: int


@dataclass(frozen=True)
class BarResult:
    name: str
    value: float
    bar: float
    ok: bool


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _raster(polygon: Sequence[Sequence[float]]) -> np.ndarray:
    canvas = Image.new('1', (RASTER_SIDE, RASTER_SIDE), 0)
    scale = RASTER_SIDE - 1
    ImageDraw.Draw(canvas).polygon([(x * scale, y * scale) for x, y in polygon], fill=1)
    return np.asarray(canvas, dtype=bool)


def polygon_iou(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> float:
    """Area IoU of two normalized polygons, rasterized; 0 when both are empty."""
    ma, mb = _raster(a), _raster(b)
    union = int(np.logical_or(ma, mb).sum())
    return int(np.logical_and(ma, mb).sum()) / union if union else 0.0


def match(reference: Sequence[Cand], got: Sequence[Cand]) -> list[tuple[int, int]]:
    """Greedy one-to-one pairs ``(reference index, got index)``: the reference's best scores first,
    each taking the unmatched candidate of the most box overlap, at least ``MATCH_BOX_IOU``."""
    taken: set[int] = set()
    pairs: list[tuple[int, int]] = []
    for r in sorted(range(len(reference)), key=lambda i: -reference[i].score):
        best, best_iou = None, MATCH_BOX_IOU
        for g, cand in enumerate(got):
            if g in taken:
                continue
            overlap = box_iou(reference[r].bbox, cand.bbox)
            if overlap >= best_iou:
                best, best_iou = g, overlap
        if best is not None:
            taken.add(best)
            pairs.append((r, best))
    return pairs


def _f1(tp: int, fp: int, fn: int) -> float:
    denominator = 2 * tp + fp + fn
    return 1.0 if denominator == 0 else 2 * tp / denominator


def _off_cut(cands: Sequence[Cand]) -> list[Cand]:
    return [c for c in cands if abs(c.score - SCORE_CUT) > CUT_BAND]


def compare(reference: Sequence[Sequence[Cand]], got: Sequence[Sequence[Cand]]) -> Metrics:
    """The metrics over parallel lists: one candidate list per (image, prompt), in the same order."""
    if len(reference) != len(got):
        msg = f'{len(reference)} reference sets against {len(got)} answered'
        raise ValueError(msg)
    ious: list[float] = []
    errors: list[float] = []
    tp = fp = fn = tp_off = fp_off = fn_off = 0
    missing = 0
    for ref, out in zip(reference, got, strict=True):
        pairs = match(ref, out)
        tp += len(pairs)
        fn += len(ref) - len(pairs)
        fp += len(out) - len(pairs)
        for r, g in pairs:
            errors.append(abs(ref[r].score - out[g].score))
            ref_polygon, got_polygon = ref[r].polygon, out[g].polygon
            if ref_polygon is None or got_polygon is None:
                missing += 1
                ious.append(0.0)
            else:
                ious.append(polygon_iou(ref_polygon, got_polygon))
        ref_off, out_off = _off_cut(ref), _off_cut(out)
        pairs_off = match(ref_off, out_off)
        tp_off += len(pairs_off)
        fn_off += len(ref_off) - len(pairs_off)
        fp_off += len(out_off) - len(pairs_off)
    return Metrics(
        mean_mask_iou=float(np.mean(ious)) if ious else 0.0,
        f1=_f1(tp, fp, fn),
        f1_off_cut=_f1(tp_off, fp_off, fn_off),
        score_mae=float(np.mean(errors)) if errors else 0.0,
        matched=tp,
        reference_total=sum(len(r) for r in reference),
        got_total=sum(len(g) for g in got),
        missing_polygons=missing,
    )


def verdict(
    metrics: Metrics, bars: Bars = Bars(), *, ap: tuple[float, float] | None = None
) -> list[BarResult]:
    """Every bar with its value. ``ap`` is ``(reference AP, measured AP)`` from the harness; without
    it the AP bar is not reported (the run is then not a full Gate 2 verdict)."""
    results = [
        BarResult(
            'mean matched mask IoU',
            metrics.mean_mask_iou,
            bars.mask_iou,
            metrics.mean_mask_iou >= bars.mask_iou,
        ),
        BarResult(
            'set F1 (off the 0.5 cut)', metrics.f1_off_cut, bars.f1, metrics.f1_off_cut >= bars.f1
        ),
        BarResult(
            'score MAE', metrics.score_mae, bars.score_mae, metrics.score_mae <= bars.score_mae
        ),
    ]
    if ap is not None:
        gap = abs(ap[0] - ap[1])
        results.append(BarResult('COCO mask AP gap', gap, bars.ap_gap, gap <= bars.ap_gap))
    return results


def load_reference(path: Path) -> list[dict[str, Any]]:
    """The frozen reference: ``{"images": [{"image": name, "prompts": [{"prompt", "min_score",
    "max_candidates", "candidates": [{"bbox_norm", "score", "mask_polygon"}]}]}]}``; the list of images."""
    body = json.loads(path.read_text())
    images = body.get('images') if isinstance(body, dict) else None
    if not isinstance(images, list) or not images:
        msg = f'{path}: no "images" list'
        raise ValueError(msg)
    return images


def cands_from_wire(raw: Sequence[dict[str, Any]]) -> list[Cand]:
    """Candidates of a reference file or a service answer (the same keys)."""
    out = []
    for c in raw:
        polygon = c.get('mask_polygon')
        x1, y1, x2, y2 = (float(v) for v in c['bbox_norm'])
        out.append(
            Cand(
                (x1, y1, x2, y2),
                float(c['score']),
                tuple((float(x), float(y)) for x, y in polygon) if polygon else None,
            )
        )
    return out
