"""Run R5c (plan 17 section 3.1): a registered re-fit of the closed-eyes operating point on CEW.

    python -m scripts.research.photo_quality.eyes_refit extract --model M.task --root CEW_DIR --out ROWS.json
    python -m scripts.research.photo_quality.eyes_refit refit   --rows ROWS.json [--out RESULT.json]

``extract`` runs the Face Landmarker on the CPU (mediapipe 1.3.0, as R5b) and writes one row per CEW
image. ``refit`` needs only numpy: for each of the 5 R5 split seeds and both directions the threshold
with the highest recall at fit-half precision at least 0.95 (a tie goes to the higher threshold) is
scored on the other half. Arm E0 (blendshape rule) decides; E1 (eye aspect ratio) is reported beside
it and decides nothing. Bar, unchanged from R5: precision at least 0.90 and recall at least 0.80 in
all 10 half-directions, not-found share at most 0.10. A pass is "passes the R5 bar after a re-fit".
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from scripts.research.photo_quality import eyes
from scripts.research.photo_quality.score import wilson


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

FIT_PRECISION = 0.95
BAR_PRECISION = 0.90
BAR_RECALL = 0.80
BAR_NOT_FOUND = 0.10
R5B_MEAN_RECALL = 0.970
SEEDS = range(5)
ARMS = {'E0': 'closed', 'E1': 'ear'}


def _scored(scores: np.ndarray, labels: np.ndarray, t: float) -> dict[str, Any]:
    pred = scores >= t
    tp = int((pred & (labels == 1)).sum())
    predicted, actual = int(pred.sum()), int((labels == 1).sum())
    precision, recall = eyes.precision_recall(scores, labels, t)
    return {
        'threshold': t,
        'precision': precision,
        'precision_wilson95': wilson(tp, predicted),
        'recall': recall,
        'recall_wilson95': wilson(tp, actual),
        'n': len(labels),
        'predicted': predicted,
        'tp': tp,
        'passes': precision >= BAR_PRECISION and recall >= BAR_RECALL,
    }


def refit_arm(usable: Sequence[Mapping[str, Any]], key: str) -> dict[str, Any]:
    """The 10 half-directions of one arm and its full-set cut at precision 0.95."""
    scores = np.asarray([r[key] for r in usable], dtype=np.float64)
    labels = np.asarray([r['closed_label'] for r in usable])
    directions: list[dict[str, Any]] = []
    for seed in SEEDS:
        a, b = eyes.halves(len(usable), seed)
        for fit, test in ((a, b), (b, a)):
            t = eyes.fit_closed_threshold(scores[fit].tolist(), labels[fit].tolist(), FIT_PRECISION)
            row = (
                {'threshold': None, 'passes': False}
                if t is None
                else _scored(scores[test], labels[test], t)
            )
            directions.append({'seed': seed, 'fit_n': len(fit), **row})
    full = eyes.fit_closed_threshold(scores.tolist(), labels.tolist(), FIT_PRECISION)
    scored = [d for d in directions if d['threshold'] is not None]
    return {
        'directions': directions,
        'passing': sum(d['passes'] for d in directions),
        'precision_min': min((d['precision'] for d in scored), default=None),
        'recall_mean': statistics.fmean(d['recall'] for d in scored) if scored else None,
        'recall_min': min((d['recall'] for d in scored), default=None),
        'full_cut': full,
        'full_set': None if full is None else _scored(scores, labels, full),
    }


def refit(rows: list[dict[str, Any]]) -> dict[str, Any]:
    usable = eyes.select_faces(rows)
    not_found = 1 - sum(bool(r['found']) for r in rows) / max(len(rows), 1)
    result: dict[str, Any] = {
        'images': len(rows),
        'usable': len(usable),
        'closed': sum(r['closed_label'] for r in usable),
        'not_found_share': not_found,
    }
    for arm, key in ARMS.items():
        if all(key in r for r in usable):
            result[arm] = refit_arm(usable, key)
    e0 = result['E0']
    e0['recall_cost_vs_r5b'] = (
        None if e0['recall_mean'] is None else R5B_MEAN_RECALL - e0['recall_mean']
    )
    result['verdict'] = (
        'passes the R5 bar after a re-fit'
        if e0['passing'] == 10 and not_found <= BAR_NOT_FOUND
        else 'fails the R5 bar after a re-fit'
    )
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    ex = sub.add_parser('extract')
    ex.add_argument('--model', type=Path, required=True)
    ex.add_argument('--root', type=Path, required=True)
    ex.add_argument('--out', type=Path, required=True)
    rf = sub.add_parser('refit')
    rf.add_argument('--rows', type=Path, required=True)
    rf.add_argument('--out', type=Path, default=None)
    args = ap.parse_args(argv)
    if args.cmd == 'extract':
        lm = eyes.Landmarker(args.model)
        try:
            rows, _ = eyes.cew_rows(lm, args.root, None)
        finally:
            lm.close()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rows))
        return 0
    result = refit(json.loads(args.rows.read_text()))
    text = json.dumps(result, indent=1, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    sys.stdout.write(text + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
