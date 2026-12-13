"""Accuracy before speed: are the three stacks doing equal work? Also D1's two bars for FP16 detectors.

Plan 05 section 5.4 step 6 and section 4.3 D1. Pure comparison of result files; no stack is run here (the files come
from ``dump.py``).

Inputs, all JSON:
- ground truth: the pycocotools dict of the evaluated photos (``dump.py ground-truth``; category id = index + 1) and the
  list of class names in that order. Class identity is the NAME: a stack's own class index is never read;
- one detections file per stack: ``{"set_name": ..., "detections": {"<image id>": [{"class": name, "box": [x1,y1,x2,y2],
  "score": s}]}}``. Agreement uses boxes with score at least ``--conf`` (the deployed operating point, default 0.25);
- optionally one faces file per stack: ``{"faces": {"<image id>": [{"box": [x1,y1,x2,y2] normalised, "embedding": [...]}]}}``.

Bars, chosen here before any run and echoed in every output under ``bars`` so they cannot be tuned after the results:
- pairwise, at least 98 % of photos agree: every box with score of at least ``conf + 0.05`` pairs with a box of the same
  class name at IoU 0.9 or more, one to one, and so does every such box of the other stack. A box within 0.05 of the
  operating score is borderline (a score of 0.249 against 0.251 is a rounding difference of two resize paths, not a
  different decision): it may stay unpaired, and it may serve as a partner;
- COCO mAP50-95 within 0.3 point (0.003) of the other stack's, on the evaluated photos only, and above a sanity floor of
  0.1: a scorer that returned nothing must not pass as "0 equals 0";
- faces, only for the pair B-C (the TensorRT-against-native comparison of plan 05 step 6): faces matched by box IoU of
  at least 0.9, minimum cosine of at least 0.999 over the matched pairs. The other pairs report the same figures
  without a bar. Faces are compared on matched boxes because each stack aligns its own crops from its own SCRFD boxes
  and landmarks; a route that feeds identical aligned crops to every ArcFace does not exist in all three stacks.
  Face-box agreement (the share of faces matched) is reported beside the cosine.

Also reported, not gated: box-level agreement by COCO size class (small under 32 squared pixels, medium under 96
squared, large) and ``ap_small``; mAP and ``ap_small`` come from ``scripts/curation/bakeoff/metrics.py``.

Every pair carries ``private``: true unless both detection files name a public input set (``rules.PUBLIC_SETS``) and
neither is scored against DeepStream output. Exit status 1 when any pair is not equal work.

D1 (FP16 detector) adds, on COCO val2017: (a) mAP50-95 at most 0.3 point below both references (our FP32 and v0.7.0's
TensorRT) and agreement at IoU 0.9 of at least 0.98 against both; (b) the MLPerf rule: FP16 mAP at least 99 % of our
FP32 mAP (MLPerf's closed-division target); and the delta of ``op_frame_engine_model_fp16_non_finite_total`` over the
run equal to 0. With an FP32 mAP near 0.47 the MLPerf 1 % is 0.0047, wider than the 0.3-point bar, so rule (b) never
binds above an mAP of 0.30 and the 0.3-point bar decides.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from scripts.curation.bakeoff.backends.base import Detection
from scripts.curation.bakeoff.metrics import CocoMetrics, coco_eval, detections_to_coco
from scripts.research.bench3 import rules


AGREE_MIN = 0.98
IOU_AGREE = 0.9
MAP_POINT = 0.003
MAP_FLOOR = 0.1
COSINE_MIN = 0.999
COSINE_PAIR = 'B-C'
MLPERF_RATIO = 0.99
OPERATING_CONF = 0.25
BORDERLINE = 0.05
SMALL_AREA = 32 * 32
MEDIUM_AREA = 96 * 96

BARS = {
    'agreement_min': AGREE_MIN,
    'iou': IOU_AGREE,
    'borderline_score_margin': BORDERLINE,
    'map_point': MAP_POINT,
    'map_floor': MAP_FLOOR,
    'cosine_min': COSINE_MIN,
    'cosine_pair': COSINE_PAIR,
}

Dets = dict[str, list[dict[str, Any]]]


class AccuracyError(ValueError):
    """An input that cannot give a verdict (no mAP, a different photo list): refused, never read as zero."""


def iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _area(box: list[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def size_class(box: list[float]) -> str:
    area = _area(box)
    if area < SMALL_AREA:
        return 'small'
    return 'medium' if area < MEDIUM_AREA else 'large'


def match_boxes(
    a: list[dict[str, Any]], b: list[dict[str, Any]], iou_thr: float
) -> list[tuple[int, int]]:
    """One-to-one pairs of the same class name with IoU of at least ``iou_thr``, greedy by descending IoU."""
    candidates = sorted(
        (
            (iou(x['box'], y['box']), i, j)
            for i, x in enumerate(a)
            for j, y in enumerate(b)
            if x['class'] == y['class']
        ),
        reverse=True,
    )
    used_a: set[int] = set()
    used_b: set[int] = set()
    pairs = []
    for value, i, j in candidates:
        if value < iou_thr:
            break
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            pairs.append((i, j))
    return pairs


def _split(
    dets: list[dict[str, Any]], conf: float, margin: float
) -> tuple[list[dict[str, Any]], set[int]]:
    """The boxes at or above ``conf - margin`` and the indexes of those that are sure (``conf + margin`` or more)."""
    loose = [d for d in dets if d['score'] >= conf - margin]
    return loose, {i for i, d in enumerate(loose) if d['score'] >= conf + margin}


def photo_agrees(
    a: list[dict[str, Any]],
    b: list[dict[str, Any]],
    iou_thr: float = IOU_AGREE,
    conf: float = 0.0,
    margin: float = 0.0,
) -> bool:
    """Both lists hold the same boxes: every sure box of either side pairs one to one with a box of the other."""
    loose_a, sure_a = _split(a, conf, margin)
    loose_b, sure_b = _split(b, conf, margin)
    pairs = match_boxes(loose_a, loose_b, iou_thr)
    return sure_a <= {i for i, _ in pairs} and sure_b <= {j for _, j in pairs}


def agreement(
    a: Dets,
    b: Dets,
    iou_thr: float = IOU_AGREE,
    conf: float = OPERATING_CONF,
    margin: float = BORDERLINE,
) -> float:
    if set(a) != set(b):
        raise AccuracyError('the photo lists differ between the two stacks')
    if not a:
        raise AccuracyError('no photos')
    return sum(photo_agrees(a[k], b[k], iou_thr, conf, margin) for k in a) / len(a)


def agreement_by_size(
    a: Dets,
    b: Dets,
    iou_thr: float = IOU_AGREE,
    conf: float = OPERATING_CONF,
    margin: float = BORDERLINE,
) -> dict[str, float | None]:
    """Share of sure boxes of both stacks that pair, by COCO size class (None when the class has no box)."""
    sure = {'small': 0, 'medium': 0, 'large': 0}
    paired = {'small': 0, 'medium': 0, 'large': 0}
    for key in a:
        loose_a, sure_a = _split(a[key], conf, margin)
        loose_b, sure_b = _split(b[key], conf, margin)
        pairs = match_boxes(loose_a, loose_b, iou_thr)
        got_a, got_b = {i for i, _ in pairs}, {j for _, j in pairs}
        for loose, sures, got in ((loose_a, sure_a, got_a), (loose_b, sure_b, got_b)):
            for i in sures:
                sure[size_class(loose[i]['box'])] += 1
                paired[size_class(loose[i]['box'])] += i in got
    return {k: (paired[k] / sure[k] if sure[k] else None) for k in sure}


def _detection(d: dict[str, Any], names: list[str]) -> Detection:
    x1, y1, x2, y2 = d['box']
    return Detection(x1, y1, x2, y2, float(d['score']), names.index(d['class']))


def coco_metrics(dets: Dets, coco_gt: dict[str, Any], names: list[str]) -> CocoMetrics:
    """COCO metrics through the bake-off scorer on the photos of ``dets`` only; a class not in ``names`` is dropped."""
    wanted = {int(k) for k in dets}
    gt = {
        **coco_gt,
        'images': [i for i in coco_gt['images'] if i['id'] in wanted],
        'annotations': [a for a in coco_gt['annotations'] if a['image_id'] in wanted],
    }
    if {i['id'] for i in gt['images']} != wanted:
        raise AccuracyError('the detections name photos the ground truth does not have')
    by_image: dict[int, list[Detection]] = {
        int(image): [_detection(d, names) for d in records if d['class'] in names]
        for image, records in dets.items()
    }
    return coco_eval(gt, detections_to_coco(by_image, None), range(len(names))).overall


def map_of(metrics: CocoMetrics, who: str, floor: float = MAP_FLOOR) -> float:
    """mAP50-95, refusing None and anything under the sanity floor (a failed scorer is not 'equal at zero')."""
    value = metrics.map_50_95
    if value is None:
        raise AccuracyError(f'{who}: the scorer returned no mAP')
    if value < floor:
        raise AccuracyError(
            f'{who}: mAP {value:.4f} is below the sanity floor {floor}: the run is not valid'
        )
    return float(value)


def match_faces(
    a: list[dict[str, Any]], b: list[dict[str, Any]], iou_thr: float = IOU_AGREE
) -> list[tuple[int, int]]:
    """Faces of one photo paired one to one by box IoU of at least ``iou_thr`` (every face has the one class)."""
    return match_boxes(
        [{**f, 'class': 'face'} for f in a], [{**f, 'class': 'face'} for f in b], iou_thr
    )


def face_stats(
    a: dict[str, list[dict[str, Any]]], b: dict[str, list[dict[str, Any]]]
) -> dict[str, Any]:
    """Cosine over matched faces (minimum and 0.1th percentile) and the share of faces that matched."""
    if set(a) != set(b):
        raise AccuracyError('the photo lists differ between the two stacks (faces)')
    cosines: list[float] = []
    total = 0
    for key, faces_a in a.items():
        faces_b = b[key]
        total += len(faces_a) + len(faces_b)
        for i, j in match_faces(faces_a, faces_b):
            u = np.asarray(faces_a[i]['embedding'], float)
            v = np.asarray(faces_b[j]['embedding'], float)
            cosines.append(float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v))))
    if not cosines:
        raise AccuracyError('no face matched between the two stacks')
    return {
        'matched': len(cosines),
        'face_box_agreement': 2 * len(cosines) / total if total else None,
        'min_cosine': min(cosines),
        'p0_1_cosine': float(np.percentile(cosines, 0.1)),
    }


def pair_verdict(
    *,
    agreement: float,
    map_a: float,
    map_b: float,
    faces: dict[str, Any] | None = None,
    cosine_bar: bool = False,
) -> dict[str, Any]:
    failures = []
    if agreement < AGREE_MIN:
        failures.append(f'agreement {agreement:.4f} is below {AGREE_MIN}')
    if abs(map_a - map_b) > MAP_POINT + 1e-12:
        failures.append(f'mAP50-95 differs by {abs(map_a - map_b) * 100:.2f} points, more than 0.3')
    if faces is not None and cosine_bar and faces['min_cosine'] < COSINE_MIN:
        failures.append(f'minimum cosine {faces["min_cosine"]:.5f} is below {COSINE_MIN}')
    return {
        'equal_work': not failures,
        'failures': failures,
        'agreement': agreement,
        'map_a': map_a,
        'map_b': map_b,
        'faces': faces,
    }


def d1_verdict(
    *,
    map_fp16: float,
    map_fp32: float,
    map_trt: float,
    agree_fp32: float,
    agree_trt: float,
    non_finite_delta: int,
) -> dict[str, Any]:
    failures = []
    for label, ref in (('our FP32', map_fp32), ("v0.7.0's TensorRT", map_trt)):
        if ref - map_fp16 > MAP_POINT + 1e-12:
            failures.append(
                f'mAP50-95 is {(ref - map_fp16) * 100:.2f} points below {label}, more than 0.3'
            )
    if agree_fp32 < AGREE_MIN:
        failures.append(f'agreement against our FP32 is {agree_fp32:.4f}, below {AGREE_MIN}')
    if agree_trt < AGREE_MIN:
        failures.append(
            f"agreement against v0.7.0's TensorRT is {agree_trt:.4f}, below {AGREE_MIN}"
        )
    if map_fp16 < MLPERF_RATIO * map_fp32:
        failures.append(
            f'MLPerf rule: FP16 mAP is {map_fp16 / map_fp32:.4f} of FP32, below {MLPERF_RATIO}'
        )
    if non_finite_delta != 0:
        failures.append(
            f'op_frame_engine_model_fp16_non_finite_total moved by {non_finite_delta}, not 0 (non-finite images)'
        )
    return {'pass': not failures, 'failures': failures, 'bars': BARS}


def _load(path: Path) -> dict[str, Any]:
    doc: dict[str, Any] = json.loads(path.read_text())
    return doc


def _split_pairs(items: list[str]) -> dict[str, Path]:
    out = {}
    for item in items:
        name, _, path = item.partition('=')
        out[name] = Path(path)
    return out


def _pair_private(docs: dict[str, dict[str, Any]], x: str, y: str) -> bool:
    """A pair is private unless both files name a public input set and neither reference is DeepStream output."""
    return any(
        not rules.set_is_public(docs[s].get('set_name', ''))
        or docs[s].get('reference', '') == 'deepstream'
        for s in (x, y)
    )


def _cmd_pair(args: argparse.Namespace) -> int:
    gt = _load(args.gt)
    names = json.loads(args.names.read_text())
    docs = {k: _load(p) for k, p in _split_pairs(args.stack).items()}
    stacks = {k: d['detections'] for k, d in docs.items()}
    maps = {k: coco_metrics(d, gt, names) for k, d in stacks.items()}
    values = {k: map_of(m, k) for k, m in maps.items()}
    faces = {k: _load(p)['faces'] for k, p in _split_pairs(args.faces).items()}
    pairs: dict[str, Any] = {}
    for x, y in itertools.combinations(sorted(stacks), 2):
        key = f'{x}-{y}'
        face = face_stats(faces[x], faces[y]) if x in faces and y in faces else None
        verdict = pair_verdict(
            agreement=agreement(stacks[x], stacks[y], conf=args.conf),
            map_a=values[x],
            map_b=values[y],
            faces=face,
            cosine_bar=key == COSINE_PAIR,
        )
        verdict['agreement_by_size'] = agreement_by_size(stacks[x], stacks[y], conf=args.conf)
        verdict['private'] = _pair_private(docs, x, y)
        pairs[key] = verdict
    report = {
        'bars': BARS,
        'conf': args.conf,
        'pairs': pairs,
        'metrics': {k: {'map_50_95': m.map_50_95, 'ap_small': m.ap_small} for k, m in maps.items()},
    }
    print(json.dumps(report, indent=2))
    return 0 if all(v['equal_work'] for v in pairs.values()) else 1


def _cmd_d1(args: argparse.Namespace) -> int:
    gt = _load(args.gt)
    names = json.loads(args.names.read_text())
    fp16, fp32, trt = (_load(p)['detections'] for p in (args.fp16, args.fp32, args.trt))
    m16, m32, mtrt = (coco_metrics(d, gt, names) for d in (fp16, fp32, trt))
    verdict = d1_verdict(
        map_fp16=map_of(m16, 'fp16'),
        map_fp32=map_of(m32, 'fp32'),
        map_trt=map_of(mtrt, 'trt'),
        agree_fp32=agreement(fp16, fp32, conf=args.conf),
        agree_trt=agreement(fp16, trt, conf=args.conf),
        non_finite_delta=args.non_finite_delta,
    )
    verdict['ap_small'] = {'fp16': m16.ap_small, 'fp32': m32.ap_small, 'trt': mtrt.ap_small}
    print(json.dumps(verdict, indent=2))
    return 0 if verdict['pass'] else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('pair', help='pairwise equal-work check of two or three stacks')
    p.add_argument('--gt', type=Path, required=True)
    p.add_argument('--names', type=Path, required=True)
    p.add_argument('--stack', action='append', default=[], metavar='NAME=FILE', required=True)
    p.add_argument('--faces', action='append', default=[], metavar='NAME=FILE')
    p.add_argument('--conf', type=float, default=OPERATING_CONF)
    p.set_defaults(func=_cmd_pair)
    d = sub.add_parser('d1', help='the two D1 bars for an FP16 detector')
    d.add_argument('--gt', type=Path, required=True)
    d.add_argument('--names', type=Path, required=True)
    d.add_argument('--fp16', type=Path, required=True)
    d.add_argument('--fp32', type=Path, required=True)
    d.add_argument('--trt', type=Path, required=True, help="v0.7.0's TensorRT outputs (stack B)")
    d.add_argument('--non-finite-delta', type=int, required=True)
    d.add_argument('--conf', type=float, default=OPERATING_CONF)
    d.set_defaults(func=_cmd_d1)
    args = ap.parse_args(argv)
    try:
        return int(args.func(args))
    except AccuracyError as exc:
        print(f'accuracy_equal: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
