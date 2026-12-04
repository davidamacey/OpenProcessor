"""Score the candidate colour rules of ``colour_rules.py`` on the truth set and on the first judge pass.

* Truth: ``truth/`` (README there): 600 random COCO photos of the 12,000, each with the colours one vision
  annotator called prominent (``truth_j1.json`` 001-300, the tuning half; ``truth_j2.json`` 301-600, the
  held-out half). Per colour: precision, recall, F1; a colour with fewer than ``MIN_POSITIVES`` true photos
  in a half is flagged unmeasured.
* Counts: how many of all photos get each colour.
* First judge pass (``--verdicts`` and ``--w10-map``): the 50 photos per colour the product served on w10,
  with the judges' no / unsure / yes. ``kept``: how many of them the rule still gives that colour;
  ``yes|kept``: the share of those judged yes (unsure counted as yes, as the gate count was read); ``auc``: how
  well the rule's strength orders yes above no among the 50 (0.5 is chance), the evidence for rule (e).

``--tune`` searches the thresholds of a rule on the tuning half only (macro F0.5 over the measured colours:
precision weighs more because the gate is a precision bar) and prints the best settings with their held-out
scores.

Usage:
    .venv/bin/python scripts/research/colour_names/evaluate.py STATS.npz [--w10-map MAP.json --verdicts V.json]
        [--rules a_current,b_floor,...] [--tune d_lch] [--json OUT.json]
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import replace
from pathlib import Path

import colour_rules as rules
import numpy as np


HERE = Path(__file__).resolve().parent
TRUTH = HERE / 'truth'
MIN_POSITIVES = 15
NAMES = list(rules.models.NAMES)


def load_truth(stats: rules.Stats) -> tuple[np.ndarray, np.ndarray]:
    """``(rows, labels)``: the stats row of each truth photo, and ``[600, 11]`` bool labels (in 001-600 order)."""
    sample = json.loads((TRUTH / 'sample.json').read_text())
    labels = {
        **json.loads((TRUTH / 'truth_j1.json').read_text()),
        **json.loads((TRUTH / 'truth_j2.json').read_text()),
    }
    where = {f: i for i, f in enumerate(stats.files)}
    keys = sorted(sample)
    rows = np.array([where[sample[k]] for k in keys])
    y = np.array([[n in labels[k] for n in NAMES] for k in keys])
    return rows, y


def prf(pred: np.ndarray, y: np.ndarray) -> list[dict[str, float | int]]:
    out = []
    for c in range(len(NAMES)):
        tp = int((pred[:, c] & y[:, c]).sum())
        fp = int((pred[:, c] & ~y[:, c]).sum())
        fn = int((~pred[:, c] & y[:, c]).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        out.append({'p': p, 'r': r, 'f1': f1, 'pos': tp + fn, 'pred': tp + fp})
    return out


def f_beta(rows: list[dict[str, float | int]], beta: float = 0.5) -> float:
    vals = []
    for m in rows:
        if m['pos'] < MIN_POSITIVES:
            continue
        p, r = float(m['p']), float(m['r'])
        b2 = beta * beta
        vals.append((1 + b2) * p * r / (b2 * p + r) if p + r else 0.0)
    return float(np.mean(vals))


def auc(score: np.ndarray, yes: np.ndarray) -> float:
    pos, neg = score[yes], score[~yes]
    if not len(pos) or not len(neg):
        return float('nan')
    greater = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(greater / (len(pos) * len(neg)))


def judged(
    stats: rules.Stats, w10_map: Path, verdicts: Path
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per colour: the stats rows of the w10 first-50 and whether each was judged yes (unsure as yes)."""
    m = json.loads(w10_map.read_text())
    v = json.loads(verdicts.read_text())
    where = {f: i for i, f in enumerate(stats.files)}
    out = {}
    for colour, tiles in m.items():
        no = set(v.get(colour, {}).get('no', []))
        keys = sorted(tiles)
        out[colour] = (
            np.array([where[tiles[k]] for k in keys]),
            np.array([k not in no for k in keys]),
        )
    return out


def p_top(
    s: np.ndarray, keep: np.ndarray, rows: np.ndarray, y: np.ndarray
) -> dict[str, list[list[float]]]:
    """Per colour and per rank in :data:`TOP_RANKS`: ``[precision, truth photos]`` of the truth photos that rank
    within the first ``k`` of all photos when the filter orders its members by strength (rule e). The first 50 of
    12,000 hold only about 2 of the 600 truth photos, so the head is read at wider ranks: a precision that rises
    from rank 1,200 to rank 600 says ordering by strength puts the clear photos first."""
    out: dict[str, list[list[float]]] = {}
    for c, name in enumerate(NAMES):
        ranked = np.where(keep[:, c], s[:, c], -np.inf)
        rank = np.empty(len(ranked), dtype=np.int64)
        rank[np.argsort(-ranked, kind='stable')] = np.arange(len(ranked))
        cells = []
        for k in TOP_RANKS:
            inside = (rank[rows] < k) & keep[rows, c]
            cells.append(
                [float(y[inside, c].mean()) if inside.any() else float('nan'), int(inside.sum())]
            )
        out[name] = cells
    return out


def score(
    stats: rules.Stats, rule: rules.Rule, rows: np.ndarray, y: np.ndarray, j: dict | None
) -> dict:
    s = rules.strengths(stats, rule)
    keep = rules.members(stats, rule, s)
    half = len(rows) // 2
    res: dict = {
        'rule': rule.__dict__,
        'tune': prf(keep[rows[:half]], y[:half]),
        'held_out': prf(keep[rows[half:]], y[half:]),
        'all': prf(keep[rows], y),
        'count': keep.sum(axis=0).tolist(),
        'p_top': p_top(s, keep, rows, y),
    }
    if j:
        res['w10'] = {}
        for c, name in enumerate(NAMES):
            jr, yes = j[name]
            k = keep[jr, c]
            res['w10'][name] = {
                'kept': int(k.sum()),
                'yes_given_kept': float(yes[k].mean()) if k.any() else float('nan'),
                'auc': auc(s[jr, c], yes),
            }
    return res


def table(res: dict) -> str:
    lines = [
        f'== {res["rule"]["name"]}  F0.5 tune {f_beta(res["tune"]):.3f} held-out {f_beta(res["held_out"]):.3f}'
    ]
    lines.append(
        'colour   P(600) R(600) F1    pos  n/12k  P@600(n) P@1200(n)  w10 kept yes|kept auc'
    )
    for c, name in enumerate(NAMES):
        a = res['all'][c]
        flag = '*' if a['pos'] < 2 * MIN_POSITIVES else ' '
        w = res.get('w10', {}).get(name, {})
        lines.append(
            f'{name:7s}{flag} {a["p"]:.2f}   {a["r"]:.2f}   {a["f1"]:.2f}  {a["pos"]:3d}  {res["count"][c]:5d}'
            + ''.join(f'  {p:.2f}({n:2d})' for p, n in res['p_top'][name])
            + (f'   {w["kept"]:3d}  {w["yes_given_kept"]:.2f}     {w["auc"]:.2f}' if w else '')
        )
    return '\n'.join(lines)


TUNE_GRID = {
    'hue_min': [0.04, 0.06, 0.08, 0.10, 0.15, 0.20],
    'neutral_min': [0.35, 0.45, 0.55, 0.65],
    'chromatic_max': [0.15, 0.30, 0.50, 1.0],
    'chroma_full': [0.0, 30.0, 60.0],
}
#: Ranks of the whole set (strongest first, members only) the head precision is read at.
TOP_RANKS = (600, 1200)


def tune(
    stats: rules.Stats, base: rules.Rule, rows: np.ndarray, y: np.ndarray, top: int = 8
) -> list[tuple[float, float, rules.Rule]]:
    half = len(rows) // 2
    found = []
    for values in itertools.product(*TUNE_GRID.values()):
        rule = replace(base, **dict(zip(TUNE_GRID, values, strict=True)))
        keep = rules.members(stats, rule)
        found.append(
            (
                f_beta(prf(keep[rows[:half]], y[:half])),
                f_beta(prf(keep[rows[half:]], y[half:])),
                rule,
            )
        )
    found.sort(key=lambda t: -t[0])
    return found[:top]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('stats', type=Path)
    ap.add_argument('--w10-map', type=Path)
    ap.add_argument('--verdicts', type=Path)
    ap.add_argument('--rules', default=','.join(rules.RULES))
    ap.add_argument('--tune', default='')
    ap.add_argument('--json', type=Path)
    args = ap.parse_args(argv)
    stats = rules.Stats(args.stats)
    rows, y = load_truth(stats)
    j = judged(stats, args.w10_map, args.verdicts) if args.w10_map and args.verdicts else None
    if args.tune:
        for t, h, rule in tune(stats, rules.RULES[args.tune], rows, y):
            print(f'tune {t:.3f} held-out {h:.3f}  {rule}')
        return 0
    out = {}
    for name in args.rules.split(','):
        out[name] = score(stats, rules.RULES[name], rows, y, j)
        print(table(out[name]))
    if args.json:
        args.json.write_text(json.dumps(out, indent=1))
    print(
        '* fewer than 30 true photos in the 600: precision and recall are not measured',
        file=sys.stderr,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
