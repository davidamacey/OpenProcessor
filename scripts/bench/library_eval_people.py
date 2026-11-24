#!/usr/bin/env python3
"""People evaluation on held-out identities (phase P2a-2 of the photo-library plan).

    python -I scripts/bench/library_eval_people.py --set lfw=<lfw.npz> --set calfw=<calfw.npz> \
        --set cplfw=<cplfw.npz> --out <result.json> [--seed 0]

The precision bar is registered on ``eval_faces`` (LFW, CALFW, CPLFW: one centred face per photo; section 11.5 of
``docs/design/photo_library/00_photo_library_plan.md``). ``commons_faces`` is the recall set: its identity is the
Commons depicts statement of the photo and most of its photos hold several faces, so the face nearest the centre is
often someone else, and it holds too few held-out faces for 2,000 accepted assignments.

Each ``--set`` is the stored answer of ``POST /faces/recognize`` for a labelled set, written by
``scripts/research/face_grouping/extract_embeddings.py`` (needs the stack; the evaluation itself is CPU only).
Identities are pooled over the sets by their stored name, so a person in several sets (LFW, CALFW and CPLFW share
people) is one identity, and split by identity: the thresholds are fitted on one half and every score below is
measured on the other half, whose identities the fit never saw.

Protocol (the assignment protocol of run R1, ``heldout.library_persons`` / ``best_person``): the faces of a half are
split into a library (grouped into persons) and new faces; each new face is assigned to the best person by
cosine over the person's reference faces. At or above ``auto`` it is an accepted assignment, between ``review``
and ``auto`` it is a question for the user. Reported on the test half, each rate with its count, sample size and
one-sided 95 % Clopper-Pearson bounds:

- precision of accepted assignments, against the bar below;
- recall of the people the library already holds, per face-side bin, at accept plus review and at accept only.

Registered before any score (bars are never moved; a missed bar is recorded with its cause):
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import beta


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import scripts.research.face_grouping.heldout as ho
from scripts.research.face_grouping import face_table as ft


PRECISION_BAR = 0.99  # accepted assignments, point estimate
PRECISION_LOWER_BAR = 0.985  # one-sided 95 % Clopper-Pearson lower bound
MIN_ACCEPTED = 2000  # accepted assignments on held-out identities; fewer stops the run (exit 3)
CONFIDENCE = 0.95
AUTO_GRID = ho.GRID  # cosines the accept threshold is fitted over
REVIEW = ho.REVIEW  # lower edge of the question band
REFERENCE_LIMIT = ho.FIT_LIMIT  # reference faces kept per person
LIBRARY_SHARE = ho.LIBRARY_SHARE  # share of a half's faces that form the library
SIDE_BIN_EDGES = (
    0.0,
    40.0,
    80.0,
    160.0,
    float('inf'),
)  # face side in px: sqrt(box width * box height)
MIN_BIN_SAMPLE = 100  # eligible faces a side bin needs before its recall counts as measured

EXIT_BARS_MISSED = 1
EXIT_NO_FIT = 2
EXIT_TOO_FEW = 3


# ------------------------------------------------------------------ statistics


def clopper_pearson(k: int, n: int, confidence: float = CONFIDENCE) -> tuple[float, float]:
    """One-sided ``confidence`` bounds ``(lower, upper)`` of a rate of ``k`` successes in ``n`` trials.

    Each bound is a one-sided exact bound, so (lower, upper) together cover 90 % when ``confidence`` is 0.95.
    """
    if n == 0:
        return (0.0, 1.0)
    alpha = 1.0 - confidence
    lower = 0.0 if k == 0 else float(beta.ppf(alpha, k, n - k + 1))
    upper = 1.0 if k == n else float(beta.ppf(confidence, k + 1, n - k))
    return (lower, upper)


def rate(k: int, n: int) -> dict[str, Any]:
    """A rate with its counts and Clopper-Pearson bounds."""
    lower, upper = clopper_pearson(k, n)
    return {
        'k': int(k),
        'n': int(n),
        'rate': k / n if n else None,
        'lower95': lower,
        'upper95': upper,
    }


# ------------------------------------------------------------------ loading


class Faces:
    """One face per image (the detection nearest the centre), pooled over sets."""

    def __init__(self, emb: np.ndarray, identity: np.ndarray, side_px: np.ndarray) -> None:
        self.emb = emb
        self.identity = identity
        self.side_px = side_px


def load_set(path: Path) -> Faces:
    """Main face of every image of one stored extraction; images without a detection are dropped."""
    z = np.load(path)
    n = len(z['files'])
    row, _ = ft.main_face(z['face_img'], z['box'], n)
    has = row >= 0
    pick = row[has]
    box = z['box'][pick]
    emb = z['emb'][pick].astype(np.float32)
    emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)
    w = (box[:, 2] - box[:, 0]) * z['width'][has]
    h = (box[:, 3] - box[:, 1]) * z['height'][has]
    identity = z['identity'][has].astype(str)
    return Faces(emb, identity, np.sqrt(np.maximum(w, 0) * np.maximum(h, 0)).astype(np.float32))


def pool(sets: dict[str, Faces]) -> Faces:
    parts = list(sets.values())
    return Faces(
        np.concatenate([p.emb for p in parts]),
        np.concatenate([p.identity for p in parts]),
        np.concatenate([p.side_px for p in parts]),
    )


def take(f: Faces, mask: np.ndarray) -> Faces:
    return Faces(f.emb[mask], f.identity[mask], f.side_px[mask])


# ------------------------------------------------------------------ one assignment run


def assign(f: Faces, seed: int, auto: float) -> dict[str, np.ndarray]:
    """Assignment outcome of every new face of ``f``: accepted, question, correct, eligible and its side.

    The library is a seeded share of the faces; the other faces are new. A new face is eligible when its
    identity has a library person of at least ``MIN_PERSON`` faces.
    """
    codes = np.unique(f.identity, return_inverse=True)[1].astype(np.int64)
    perm = np.random.default_rng(seed).permutation(len(codes))
    cut = int(len(codes) * LIBRARY_SHARE)
    lib, new = np.sort(perm[:cut]), np.sort(perm[cut:])
    persons = ho.library_persons(f.emb[lib], codes[lib], auto)
    zero = np.zeros(len(new), dtype=bool)
    out = {'auto': zero, 'question': zero, 'correct': zero, 'eligible': zero}
    if persons.members:
        who, score = ho.best_person(f.emb[new], f.emb[lib], persons, REFERENCE_LIMIT)
        is_auto = score >= auto
        out = {
            'auto': is_auto,
            'question': (score >= min(REVIEW, auto)) & ~is_auto,
            'correct': codes[new] == persons.identity[who],
            'eligible': np.isin(codes[new], persons.identity),
        }
    out['side_px'] = f.side_px[new]
    out['identity'] = codes[new]
    return out


def precision_row(o: dict[str, np.ndarray]) -> dict[str, Any]:
    return rate(int((o['auto'] & o['correct']).sum()), int(o['auto'].sum()))


def meets_precision(row: dict[str, Any]) -> bool:
    if not row['n']:
        return False
    return bool(row['rate'] >= PRECISION_BAR and row['lower95'] >= PRECISION_LOWER_BAR)


def fit_auto(f: Faces, seed: int) -> dict[str, Any]:
    """Lowest grid cosine whose accepted precision, with its lower bound, meets the bar on the fit half."""
    grid = []
    chosen = None
    for auto in AUTO_GRID:
        row = precision_row(assign(f, seed, auto))
        ok = meets_precision(row)
        grid.append({'auto_cosine': auto, 'ok': ok, 'precision': row})
        if ok and chosen is None:
            chosen = auto
    return {'grid': grid, 'fitted_auto_cosine': chosen}


def recall_by_side(o: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """Recall of eligible faces per face-side bin, at accept plus review and at accept only."""
    out = []
    for lo, hi in itertools.pairwise(SIDE_BIN_EDGES):
        in_bin = o['eligible'] & (o['side_px'] >= lo) & (o['side_px'] < hi)
        n = int(in_bin.sum())
        out.append(
            {
                'side_px': [lo, None if hi == float('inf') else hi],
                'identities': len(np.unique(o['identity'][in_bin])),
                'measured': n >= MIN_BIN_SAMPLE,
                'reviewed': rate(
                    int((in_bin & (o['auto'] | o['question']) & o['correct']).sum()), n
                ),
                'automatic': rate(int((in_bin & o['auto'] & o['correct']).sum()), n),
            }
        )
    return out


# ------------------------------------------------------------------ the run


def evaluate(f: Faces, seed: int) -> tuple[dict[str, Any], int]:
    """Fit on one half of the identities, score the other; return the result document and the exit code."""
    names = np.unique(f.identity)
    order = np.random.default_rng(seed).permutation(len(names))
    fit_mask = np.isin(f.identity, names[order[: len(names) // 2]])
    fit, test = take(f, fit_mask), take(f, ~fit_mask)
    if set(fit.identity) & set(test.identity):
        raise RuntimeError('an identity is in both halves')

    fitted = fit_auto(fit, seed)
    result: dict[str, Any] = {
        'seed': seed,
        'bars': {
            'precision': PRECISION_BAR,
            'precision_lower95': PRECISION_LOWER_BAR,
            'min_accepted': MIN_ACCEPTED,
        },
        'faces_fit': len(fit.emb),
        'faces_test': len(test.emb),
        'identities_fit': len(np.unique(fit.identity)),
        'identities_test': len(np.unique(test.identity)),
        'fit': fitted,
    }
    auto = fitted['fitted_auto_cosine']
    if auto is None:
        result['verdict'] = 'no cosine on the grid meets the precision bar on the fit half'
        return result, EXIT_NO_FIT
    o = assign(test, seed, auto)
    precision = precision_row(o)
    result.update(
        {
            'auto_cosine': auto,
            'review_cosine': min(REVIEW, auto),
            'accepted': int(o['auto'].sum()),
            'questions': int(o['question'].sum()),
            'precision': precision,
            'recall_by_side': recall_by_side(o),
        }
    )
    if result['accepted'] < MIN_ACCEPTED:
        result['verdict'] = (
            f'stop: {result["accepted"]} accepted assignments, fewer than {MIN_ACCEPTED}'
        )
        return result, EXIT_TOO_FEW
    ok = meets_precision(precision)
    result['verdict'] = 'precision bar met' if ok else 'precision bar missed'
    return result, 0 if ok else EXIT_BARS_MISSED


def parse_set(arg: str) -> tuple[str, Path]:
    name, sep, path = arg.partition('=')
    if not sep or not name or not path:
        raise argparse.ArgumentTypeError(f'expected NAME=PATH, got {arg!r}')
    return name, Path(path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('--set', dest='sets', type=parse_set, action='append', required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(argv)
    faces = pool({name: load_set(path) for name, path in args.sets})
    result, code = evaluate(faces, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, default=float))
    print(result['verdict'], file=sys.stderr)
    return code


if __name__ == '__main__':
    sys.exit(main())
