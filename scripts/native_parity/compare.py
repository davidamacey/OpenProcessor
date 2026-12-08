#!/usr/bin/env python3
"""Rung 3 gate: our candidate outputs against the frozen golden, judged by the ``native`` profile.

    compare.py gate --family detect --golden ref/yolo26n.npz --candidate out/yolo26n.npz
    compare.py gate --family bi1 --candidate b8.npz --repeat b8_again.npz --batch1 b1.npz
    compare.py check --family embed --metrics metrics.json

Exit code 0 = every check of the family passed, 1 = a check failed, 2 = the gate could not judge
(a metric, array, file or profile entry is missing or malformed): an input error is never a pass.
The tolerances live only in the ``native`` profile of ``scripts/bench/parity_gates.json``; this
module has none of its own. File conventions per family (keys of the ``.npz`` files):

  detect   boxes, scores (raw head); det_boxes (N,M,4), det_classes (N,M), det_count (N)
  scrfd    scores, boxes
  embed    vectors (N,D)
  ocr_det  map; db_boxes (N,M,4), db_count (N)
  ocr_rec  logits; texts (N) of strings
  bi1      any arrays; ``--candidate`` is batch 8, ``--repeat`` a second run of it, ``--batch1``
           the same rows run one at a time

Plan: docs/design/v080_rust/00_plan.md section 7, card P0.5.
"""

from __future__ import annotations

import argparse
import json
import math
import operator
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench.parity_metrics import match_boxes
from scripts.native_parity._common import PROFILE_PATH, GateInputError, load_npz, load_profile


OPS: dict[str, Callable[[float, float], bool]] = {
    '<=': operator.le,
    '>=': operator.ge,
    '<': operator.lt,
    '>': operator.gt,
}
DEFAULT_IOU_KEEP = 0.999
Arrays = dict[str, np.ndarray]


def _need(arrays: Arrays, key: str, where: str) -> np.ndarray:
    if key not in arrays:
        raise GateInputError(f'{where} has no array {key!r}')
    return arrays[key]


def _same_shape(a: np.ndarray, b: np.ndarray, key: str) -> None:
    if a.shape != b.shape:
        raise GateInputError(f'{key}: golden shape {a.shape} != candidate shape {b.shape}')


def _abs_diff(golden: Arrays, cand: Arrays, key: str) -> np.ndarray:
    g, c = _need(golden, key, 'golden'), _need(cand, key, 'candidate')
    _same_shape(g, c, key)
    return np.abs(g.astype(np.float64) - c.astype(np.float64)).ravel()


def _max_abs(golden: Arrays, cand: Arrays, key: str) -> float:
    diff = _abs_diff(golden, cand, key)
    # A NaN in either side must fail a "<=" bar, so propagate it instead of ignoring it.
    return float(np.max(diff)) if diff.size else 0.0


def _p99(golden: Arrays, cand: Arrays, key: str) -> float:
    diff = _abs_diff(golden, cand, key)
    return float(np.percentile(diff, 99)) if diff.size else 0.0


def _cosines(golden: Arrays, cand: Arrays) -> np.ndarray:
    g = _need(golden, 'vectors', 'golden').astype(np.float64)
    c = _need(cand, 'vectors', 'candidate').astype(np.float64)
    _same_shape(g, c, 'vectors')
    num = (g * c).sum(axis=1)
    den = np.linalg.norm(g, axis=1) * np.linalg.norm(c, axis=1)
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def _padded_rows(
    arrays: Arrays, boxes: str, count: str, classes: str | None, who: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    b = _need(arrays, boxes, who)
    n = _need(arrays, count, who)
    cls = _need(arrays, classes, who) if classes else np.zeros(b.shape[:2], dtype=np.int64)
    return b, n, cls


def _identical_share(
    golden: Arrays, cand: Arrays, boxes: str, count: str, classes: str | None
) -> float:
    gb, gn, gc = _padded_rows(golden, boxes, count, classes, 'golden')
    cb, cn, cc = _padded_rows(cand, boxes, count, classes, 'candidate')
    if gn.shape != cn.shape:
        raise GateInputError(f'{count}: golden shape {gn.shape} != candidate shape {cn.shape}')
    if len(gn) == 0:
        raise GateInputError(f'{count}: no images to compare')
    same = 0
    for i in range(len(gn)):
        k, m = int(gn[i]), int(cn[i])
        if k != m:
            continue
        pairs, miss_g, miss_c = match_boxes(
            gb[i, :k], gc[i, :k], cb[i, :m], cc[i, :m], DEFAULT_IOU_KEEP
        )
        same += int(not miss_g and not miss_c and len(pairs) == k)
    return same / len(gn)


def metrics_detect(golden: Arrays, cand: Arrays) -> dict[str, float]:
    return {
        'detect.box_max_abs': _max_abs(golden, cand, 'boxes'),
        'detect.box_max_abs_p99': _p99(golden, cand, 'boxes'),
        'detect.score_max_abs': _max_abs(golden, cand, 'scores'),
        'detect.keep_identical_share': _identical_share(
            golden, cand, 'det_boxes', 'det_count', 'det_classes'
        ),
    }


def metrics_scrfd(golden: Arrays, cand: Arrays) -> dict[str, float]:
    return {
        'scrfd.score_max_abs': _max_abs(golden, cand, 'scores'),
        'scrfd.box_max_abs': _max_abs(golden, cand, 'boxes'),
    }


def metrics_embed(golden: Arrays, cand: Arrays) -> dict[str, float]:
    cos = _cosines(golden, cand)
    if cos.size == 0:
        raise GateInputError('vectors: nothing to compare')
    return {
        'embed.cosine_min': float(np.min(cos)),
        'embed.cosine_median': float(np.median(cos)),
    }


def metrics_ocr_det(golden: Arrays, cand: Arrays) -> dict[str, float]:
    return {
        'ocr_det.map_max_abs': _max_abs(golden, cand, 'map'),
        'ocr_det.db_boxes_identical_share': _identical_share(
            golden, cand, 'db_boxes', 'db_count', None
        ),
    }


def metrics_ocr_rec(golden: Arrays, cand: Arrays) -> dict[str, float]:
    gt, ct = _need(golden, 'texts', 'golden'), _need(cand, 'texts', 'candidate')
    _same_shape(gt, ct, 'texts')
    if gt.size == 0:
        raise GateInputError('texts: nothing to compare')
    return {
        'ocr_rec.logits_max_abs': _max_abs(golden, cand, 'logits'),
        'ocr_rec.logits_max_abs_p99': _p99(golden, cand, 'logits'),
        'ocr_rec.text_identical_share': float(np.mean(gt == ct)),
    }


def _row_bytes(array: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(array)
    if arr.ndim == 0:
        raise GateInputError('bit identity needs arrays with a leading row axis')
    return arr.reshape(arr.shape[0], -1).view(np.uint8) if arr.size else arr.reshape(len(arr), 0)


def _rows_bit_identical(a: Arrays, b: Arrays) -> float:
    keys = sorted(set(a) | set(b))
    if not keys:
        raise GateInputError('bit identity: no arrays')
    if set(a) != set(b):
        raise GateInputError(f'bit identity: array names differ: {sorted(set(a) ^ set(b))}')
    rows = len(a[keys[0]])
    same = np.ones(rows, dtype=bool)
    for key in keys:
        _same_shape(a[key], b[key], key)
        if a[key].dtype != b[key].dtype:
            raise GateInputError(f'{key}: dtype {a[key].dtype} != {b[key].dtype}')
        if a[key].dtype.kind in 'USO':
            same &= (a[key] == b[key]).reshape(rows, -1).all(axis=1)
        else:
            same &= (_row_bytes(a[key]) == _row_bytes(b[key])).all(axis=1)
    return float(same.mean()) if rows else 1.0


def metrics_bi1(cand: Arrays, repeat: Arrays | None, batch1: Arrays | None) -> dict[str, float]:
    if repeat is None or batch1 is None:
        raise GateInputError('family bi1 needs --repeat and --batch1')
    return {
        'bi1.repeat_identical_share': _rows_bit_identical(cand, repeat),
        'bi1.batch_identical_share': _rows_bit_identical(cand, batch1),
    }


PAIR_FAMILIES: dict[str, Callable[[Arrays, Arrays], dict[str, float]]] = {
    'detect': metrics_detect,
    'scrfd': metrics_scrfd,
    'embed': metrics_embed,
    'ocr_det': metrics_ocr_det,
    'ocr_rec': metrics_ocr_rec,
}
FAMILIES = (*PAIR_FAMILIES, 'bi1')


def evaluate(
    profile: dict[str, Any], family: str, metrics: dict[str, float]
) -> list[dict[str, Any]]:
    """One result row per check of ``family``; raises ``GateInputError`` for anything unjudgeable."""
    checks = [c for c in profile['checks'] if c.get('family') == family]
    if not checks:
        raise GateInputError(f'profile has no checks for family {family!r}')
    rows = []
    for check in checks:
        name, op = check.get('metric'), check.get('op')
        if op not in OPS or not isinstance(check.get('value'), int | float):
            raise GateInputError(f'check {check.get("id")!r}: bad op or value')
        if name not in metrics:
            raise GateInputError(f'check {check["id"]}: metric {name!r} was not produced')
        got = metrics[name]
        ok = math.isfinite(got) and OPS[op](got, check['value'])
        rows.append(
            {
                'id': check['id'],
                'metric': name,
                'got': got,
                'op': op,
                'want': check['value'],
                'pass': bool(ok),
            }
        )
    return rows


def _load_optional(path: str | None) -> Arrays | None:
    return load_npz(Path(path)) if path else None


def run_gate(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, float]]:
    profile = load_profile(Path(args.profile))
    cand = load_npz(Path(args.candidate))
    if args.family == 'bi1':
        metrics = metrics_bi1(cand, _load_optional(args.repeat), _load_optional(args.batch1))
    else:
        if not args.golden:
            raise GateInputError(f'family {args.family} needs --golden')
        metrics = PAIR_FAMILIES[args.family](load_npz(Path(args.golden)), cand)
    return evaluate(profile, args.family, metrics), metrics


def run_check(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, float]]:
    try:
        metrics = json.loads(Path(args.metrics).read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise GateInputError(f'metrics file unreadable: {exc}') from exc
    if not isinstance(metrics, dict):
        raise GateInputError('metrics file must hold one JSON object')
    return evaluate(load_profile(Path(args.profile)), args.family, metrics), metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='cmd', required=True)
    for name in ('gate', 'check'):
        p = sub.add_parser(name)
        p.add_argument('--family', required=True, choices=FAMILIES)
        p.add_argument('--profile', default=str(PROFILE_PATH))
        p.add_argument('--json', help='also write the result rows here')
    gate = sub.choices['gate']
    gate.add_argument('--golden')
    gate.add_argument('--candidate', required=True)
    gate.add_argument('--repeat')
    gate.add_argument('--batch1')
    sub.choices['check'].add_argument('--metrics', required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        rows, _ = run_gate(args) if args.cmd == 'gate' else run_check(args)
    except GateInputError as exc:
        print(f'INPUT ERROR: {exc}', file=sys.stderr)
        return 2
    for row in rows:
        print(
            f'{"PASS" if row["pass"] else "FAIL"} {row["id"]}: {row["metric"]} = '
            f'{row["got"]:.6g} (want {row["op"]} {row["want"]})'
        )
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=2) + '\n', encoding='utf-8')
    return 0 if all(r['pass'] for r in rows) else 1


if __name__ == '__main__':
    sys.exit(main())
