"""Accuracy before speed: are the three stacks doing equal work? Also D1's two bars for FP16 detectors.

Plan 05 section 5.4 step 6 and section 4.3 D1. Pure comparison of result files; no stack is run here.

Inputs, all JSON:
- ground truth: the pycocotools dict of ``YoloTestSet.coco_gt`` (category id = eval class index + 1);
- names: the list of class names in eval order. Class identity is the NAME: a stack's own class index is never read;
- one detections file per stack: ``{"detections": {"<image id>": [{"class": name, "box": [x1,y1,x2,y2], "score": s}]}}``,
  written at a low score threshold so mAP has its full curve. Agreement uses boxes with score at least ``--conf``
  (the deployed operating point, default 0.25);
- optionally embeddings per stack as ``.npy`` (rows in the same photo order).

Bars (a stack that fails any is "not equal work", and its speed is never compared as equal):
- pairwise, at least 98 % of photos agree (every box pairs with a box of the same class at IoU 0.9 or more);
- COCO mAP50-95 within 0.3 point (0.003) of the other stack's;
- embeddings: the minimum cosine at least 0.999.

mAP and ``ap_small`` come from ``scripts/curation/bakeoff/metrics.py`` (one COCOeval for every backend).

D1 (FP16 detector) adds, on COCO val2017: (a) mAP50-95 at most 0.3 point below both references (our FP32 and
v0.7.0's TensorRT) and agreement at IoU 0.9 of at least 0.98 against both; (b) the MLPerf rule: FP16 mAP at least
99 % of our FP32 mAP; and the delta of ``op_frame_engine_model_fp16_fallbacks_total`` over the run equal to 0.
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


AGREE_MIN = 0.98
IOU_AGREE = 0.9
MAP_POINT = 0.003
COSINE_MIN = 0.999
MLPERF_RATIO = 0.99
OPERATING_CONF = 0.25

Dets = dict[str, list[dict[str, Any]]]


def iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def photo_agrees(
    a: list[dict[str, Any]], b: list[dict[str, Any]], iou_thr: float = IOU_AGREE, conf: float = 0.0
) -> bool:
    """Both lists hold the same boxes: each pairs with one of the same class name at IoU of at least ``iou_thr``."""
    a = [d for d in a if d['score'] >= conf]
    b = [d for d in b if d['score'] >= conf]
    if len(a) != len(b):
        return False
    free = list(b)
    for d in sorted(a, key=lambda x: -x['score']):
        best = max(
            (i for i, e in enumerate(free) if e['class'] == d['class']),
            key=lambda i: iou(d['box'], free[i]['box']),
            default=None,
        )
        if best is None or iou(d['box'], free[best]['box']) < iou_thr:
            return False
        free.pop(best)
    return True


def agreement(a: Dets, b: Dets, iou_thr: float = IOU_AGREE, conf: float = OPERATING_CONF) -> float:
    if set(a) != set(b):
        raise ValueError('the photo lists differ between the two stacks')
    if not a:
        raise ValueError('no photos')
    return sum(photo_agrees(a[k], b[k], iou_thr, conf) for k in a) / len(a)


def _detection(d: dict[str, Any], names: list[str]) -> Detection:
    x1, y1, x2, y2 = d['box']
    return Detection(x1, y1, x2, y2, float(d['score']), names.index(d['class']))


def coco_metrics(dets: Dets, coco_gt: dict[str, Any], names: list[str]) -> CocoMetrics:
    """COCO metrics through the bake-off scorer; a class not in ``names`` is dropped, never indexed."""
    by_image: dict[int, list[Detection]] = {
        int(image): [_detection(d, names) for d in records if d['class'] in names]
        for image, records in dets.items()
    }
    return coco_eval(coco_gt, detections_to_coco(by_image, None), range(len(names))).overall


def min_cosine(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape[0] != b.shape[0]:
        raise ValueError(f'row counts differ: {a.shape[0]} and {b.shape[0]}')
    num = np.einsum('ij,ij->i', a, b)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return float((num / den).min())


def pair_verdict(
    *, agreement: float, map_a: float, map_b: float, min_cosine: float | None = None
) -> dict[str, Any]:
    failures = []
    if agreement < AGREE_MIN:
        failures.append(f'agreement {agreement:.4f} is below {AGREE_MIN}')
    if abs(map_a - map_b) > MAP_POINT + 1e-12:
        failures.append(f'mAP50-95 differs by {abs(map_a - map_b) * 100:.2f} points, more than 0.3')
    if min_cosine is not None and min_cosine < COSINE_MIN:
        failures.append(f'minimum cosine {min_cosine:.5f} is below {COSINE_MIN}')
    return {
        'equal_work': not failures,
        'failures': failures,
        'agreement': agreement,
        'map_a': map_a,
        'map_b': map_b,
        'min_cosine': min_cosine,
    }


def d1_verdict(
    *,
    map_fp16: float,
    map_fp32: float,
    map_trt: float,
    agree_fp32: float,
    agree_trt: float,
    fallbacks_delta: int,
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
    if fallbacks_delta != 0:
        failures.append(
            f'op_frame_engine_model_fp16_fallbacks_total moved by {fallbacks_delta}, not 0 (fallbacks)'
        )
    return {'pass': not failures, 'failures': failures}


def _load_dets(path: Path) -> Dets:
    dets: Dets = json.loads(path.read_text())['detections']
    return dets


def _split_pairs(items: list[str]) -> dict[str, Path]:
    out = {}
    for item in items:
        name, _, path = item.partition('=')
        out[name] = Path(path)
    return out


def _cmd_pair(args: argparse.Namespace) -> int:
    gt = json.loads(args.gt.read_text())
    names = json.loads(args.names.read_text())
    stacks = {k: _load_dets(p) for k, p in _split_pairs(args.stack).items()}
    maps = {k: coco_metrics(d, gt, names) for k, d in stacks.items()}
    emb = {k: np.load(p) for k, p in _split_pairs(args.embeddings).items()}
    pairs: dict[str, Any] = {}
    for x, y in itertools.combinations(sorted(stacks), 2):
        cosine = min_cosine(emb[x], emb[y]) if x in emb and y in emb else None
        pairs[f'{x}-{y}'] = pair_verdict(
            agreement=agreement(stacks[x], stacks[y], conf=args.conf),
            map_a=maps[x].map_50_95 or 0.0,
            map_b=maps[y].map_50_95 or 0.0,
            min_cosine=cosine,
        )
    # a stack is "not equal work" when it fails against every other stack it was compared with
    bad = sorted(
        s for s in stacks if all(not v['equal_work'] for k, v in pairs.items() if s in k.split('-'))
    )
    report = {
        'pairs': pairs,
        'metrics': {k: {'map_50_95': m.map_50_95, 'ap_small': m.ap_small} for k, m in maps.items()},
        'not_equal_work': bad,
    }
    print(json.dumps(report, indent=2))
    return 0 if all(v['equal_work'] for v in pairs.values()) else 1


def _cmd_d1(args: argparse.Namespace) -> int:
    gt = json.loads(args.gt.read_text())
    names = json.loads(args.names.read_text())
    fp16, fp32, trt = (_load_dets(p) for p in (args.fp16, args.fp32, args.trt))
    m16, m32, mtrt = (coco_metrics(d, gt, names) for d in (fp16, fp32, trt))
    verdict = d1_verdict(
        map_fp16=m16.map_50_95 or 0.0,
        map_fp32=m32.map_50_95 or 0.0,
        map_trt=mtrt.map_50_95 or 0.0,
        agree_fp32=agreement(fp16, fp32, conf=args.conf),
        agree_trt=agreement(fp16, trt, conf=args.conf),
        fallbacks_delta=args.fallbacks_delta,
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
    p.add_argument('--embeddings', action='append', default=[], metavar='NAME=FILE.npy')
    p.add_argument('--conf', type=float, default=OPERATING_CONF)
    p.set_defaults(func=_cmd_pair)
    d = sub.add_parser('d1', help='the two D1 bars for an FP16 detector')
    d.add_argument('--gt', type=Path, required=True)
    d.add_argument('--names', type=Path, required=True)
    d.add_argument('--fp16', type=Path, required=True)
    d.add_argument('--fp32', type=Path, required=True)
    d.add_argument('--trt', type=Path, required=True, help="v0.7.0's TensorRT outputs (stack B)")
    d.add_argument('--fallbacks-delta', type=int, required=True)
    d.add_argument('--conf', type=float, default=OPERATING_CONF)
    d.set_defaults(func=_cmd_d1)
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == '__main__':
    sys.exit(main())
