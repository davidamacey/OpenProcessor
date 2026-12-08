"""Score ``lch3`` variants on the truth set and on the judged pool (``pool.py``).

Membership is decided by the plain (unweighted) share against the thresholds of ``e_lch2``; the order of a
colour's list is the weighted strength. For each variant: per colour, the truth-set precision and recall, how many photos of the set get the colour,
and the head read against the pool: the yes share among the judged photos of the variant's first 50 (unsure
counted as yes) and how many of those 50 a judge has seen. The pool is tuning data; the decision is a blind
judge pass on a fresh folder (``judge_folder.py`` on photos no judge has seen).

Usage:
    .venv/bin/python scripts/research/colour_names/tune_borders.py STATS.npz --repo REPO --scratch DIR
        [--grid] [--json OUT.json]
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import colour_models as models
import colour_rules as rules
import evaluate
import numpy as np
import pool as judged_pool


HEAD = 50

#: ``hue_min`` is the rule's (the membership share of a hue); every other key is an ``Lch3Weighted`` field.
#: ``chosen`` is the defaults of ``Lch3Weighted`` (rule ``g_lch3``); the others change one thing.
VARIANTS: dict[str, dict[str, float]] = {
    'chosen': {},
    'focal_and_chroma': {'focal_core': 10.0, 'focal_fall': 25.0, 'ramp': 15.0},
    'chroma_only': {'ramp': 15.0},
    'lch2_borders': {
        'red_from': 8.0,
        'yellow_from': 66.0,
        'pink_c': 20.0,
        'brown_c': 20.0,
        'brown_from': 8.0,
        'brown_to': 100.0,
    },
    'hue_min_05': {'hue_min': 0.05},
    'brown_l_42_purple_c_40': {'brown_l': 42.0, 'purple_c': 40.0},
}


def head(stats: rules.Stats, s: np.ndarray, keep: np.ndarray, c: int) -> list[str]:
    ranked = np.where(keep[:, c], s[:, c], -np.inf)
    order = np.lexsort((-np.arange(stats.n), -ranked))
    return [stats.files[r] for r in order[:HEAD] if keep[r, c]]


def run(
    stats: rules.Stats,
    name: str,
    params: dict[str, float],
    pool: judged_pool.Pool,
    rows: np.ndarray,
    y: np.ndarray,
) -> dict:
    params = dict(params)
    hue_min = params.pop('hue_min', rules.RULES['f_lch3'].hue_min)
    p = replace(models.Lch3Weighted(), **params)
    key = f'lch3:{name}'
    models.MODELS[key] = lambda: models.lch3_classes(p)
    models.WEIGHTS[key] = lambda: models.lch3_weights(p)
    models.MODELS[key + ':crisp'] = models.MODELS[key]
    # membership by the plain share, order by the weighted strength
    base = replace(rules.RULES['f_lch3'], name=name, hue_min=hue_min)
    keep = rules.members(stats, replace(base, model=key + ':crisp'))
    s = rules.strengths(stats, replace(base, model=key))
    half = len(rows) // 2
    out = {
        'params': params,
        'f05_tune': evaluate.f_beta(evaluate.prf(keep[rows[:half]], y[:half])),
        'f05_held': evaluate.f_beta(evaluate.prf(keep[rows[half:]], y[half:])),
        'truth': evaluate.prf(keep[rows], y),
        'count': keep.sum(axis=0).tolist(),
        'head': {},
    }
    for c, colour in enumerate(evaluate.NAMES):
        out['head'][colour] = pool.head_precision(colour, head(stats, s, keep, c))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('stats', type=Path)
    ap.add_argument('--repo', type=Path, required=True)
    ap.add_argument('--scratch', type=Path, required=True)
    ap.add_argument('--json', type=Path)
    args = ap.parse_args(argv)
    stats = rules.Stats(args.stats)
    rows, y = evaluate.load_truth(stats)
    pool = judged_pool.standard(args.repo, args.scratch)
    base = rules.RULES['e_lch2']
    sb = rules.strengths(stats, base)
    kb = rules.members(stats, base, sb)
    results: dict = {
        'e_lch2': {
            c: pool.head_precision(c, head(stats, sb, kb, i)) for i, c in enumerate(evaluate.NAMES)
        }
    }
    print(
        '== e_lch2 (first candidate) head yes:',
        {c: round(v[0], 2) for c, v in results['e_lch2'].items()},
    )
    for name, params in VARIANTS.items():
        r = run(stats, name, params, pool, rows, y)
        results[name] = r
        print(f'== {name} {params}  F0.5 tune {r["f05_tune"]:.3f} held-out {r["f05_held"]:.3f}')
        for c, colour in enumerate(evaluate.NAMES):
            t = r['truth'][c]
            hp, hn = r['head'][colour]
            print(
                f'  {colour:7s} P {t["p"]:.2f} R {t["r"]:.2f} n {r["count"][c]:5d}  head yes {hp:.2f} of {hn:2d} judged'
            )
    if args.json:
        args.json.write_text(json.dumps(results, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
