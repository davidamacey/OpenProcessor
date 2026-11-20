"""Held-out scoring of the face-grouping rule on identities it was not fitted on (run R1 of chapter 3).

    python -I heldout.py run <eval_dir> <out_dir> [--seed 0]        # CPU only
    python -I heldout.py compare <out_dir_a> <out_dir_b>             # paired bootstrap, a = baseline
    python -I heldout.py library <faces.npz> <out.json>              # counts only

``<eval_dir>`` holds ``lfw.npz``, ``calfw.npz``, ``cplfw.npz`` (``extract_embeddings.py``, or the same files
with another model's vectors from ``candidate_model.py``). The protocol is registered in
``docs/research/face_identity_eval.md``; this module is that protocol.

Method: merge-only average linkage. Groups merge best-first while their average pair cosine is at least the floor;
a group is never split. Without a cannot-link the partition equals ``scipy.cluster.hierarchy.linkage(method='average')``
cut with ``fcluster`` at the same cosine (a test checks it); scipy cannot take the same-photo constraint, so one merge
serves both. Group-to-group similarity is the dot product of the group sums over the group sizes.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.research.face_grouping import datasets as ds, grouping as gp, scores as sc


AUTO = 0.45
REVIEW = 0.30
GRID = tuple(round(0.30 + 0.05 * i, 2) for i in range(7))
LIMITS: tuple[int | None, ...] = (10, 20, None)
FIT_LIMIT = 20
MIN_PERSON = 3
LIBRARY_SHARE = 0.5
PRECISION_BAR = 0.99
PRECISION_LOWER_BAR = 0.985
RECALL_BAR = 0.90
MIN_AUTOMATIC = 2000


# ------------------------------------------------------------------ the merge


class _Merger:
    """State of one merge-only average-linkage run (best-first heap with versioned entries)."""

    def __init__(self, x: np.ndarray, floor: float, photo: np.ndarray | None) -> None:
        n = len(x)
        graph = gp.build_graph(x, 1, floor)
        self.floor = floor
        self.sums = np.asarray(x, dtype=np.float64).copy()
        self.size = np.ones(n, dtype=np.int64)
        self.version = np.zeros(n, dtype=np.int64)
        self.alive = np.ones(n, dtype=bool)
        self.parent = np.arange(n)
        self.photos = None if photo is None else [{int(p)} for p in photo]
        self.nbrs: list[set[int]] = [set() for _ in range(n)]
        self.heap: list[tuple[float, int, int, int, int]] = []
        for i, j, s in zip(
            graph.edge_i.tolist(), graph.edge_j.tolist(), graph.edge_sim.tolist(), strict=True
        ):
            self.nbrs[i].add(j)
            self.nbrs[j].add(i)
            self.heap.append((-s, i, j, 0, 0))
        heapq.heapify(self.heap)

    def _stale(self, a: int, b: int, va: int, vb: int) -> bool:
        return (
            not (self.alive[a] and self.alive[b]) or self.version[a] != va or self.version[b] != vb
        )

    def _blocked(self, a: int, b: int) -> bool:
        return self.photos is not None and not self.photos[a].isdisjoint(self.photos[b])

    def _absorb(self, a: int, b: int) -> int:
        if (self.size[b], -b) > (self.size[a], -a):
            a, b = b, a
        self.sums[a] += self.sums[b]
        self.size[a] += self.size[b]
        self.alive[b] = False
        self.parent[b] = a
        self.version[a] += 1
        if self.photos is not None:
            self.photos[a] |= self.photos[b]
        return a

    def _relink(self, a: int, b: int) -> None:
        for c in (self.nbrs[a] | self.nbrs[b]) - {a, b}:
            self.nbrs[c].discard(a)
            self.nbrs[c].discard(b)
            self.nbrs[c].add(a)
            self.nbrs[a].add(c)
            avg = float(self.sums[a] @ self.sums[c]) / float(self.size[a] * self.size[c])
            if avg >= self.floor:
                lo, hi = (a, c) if a < c else (c, a)
                heapq.heappush(
                    self.heap, (-avg, lo, hi, int(self.version[lo]), int(self.version[hi]))
                )
        self.nbrs[a].discard(b)

    def run(self) -> np.ndarray:
        while self.heap:
            _, a, b, va, vb = heapq.heappop(self.heap)
            if self._stale(a, b, va, vb) or self._blocked(a, b):
                continue
            keep = self._absorb(a, b)
            self._relink(keep, b if keep == a else a)
        return self._labels()

    def _labels(self) -> np.ndarray:
        parent = self.parent
        for i in range(len(parent)):
            root = i
            while parent[root] != root:
                root = parent[root]
            parent[i] = root
        return np.unique(parent, return_inverse=True)[1].astype(np.int64)


def merge_average(x: np.ndarray, floor: float, photo: np.ndarray | None = None) -> np.ndarray:
    """Group labels of the merge-only average linkage at cosine ``floor`` over L2-normalised rows.

    ``photo`` (one id per row) switches the cannot-link on: groups holding a face of the same photo never merge.
    """
    if len(x) == 0:
        return np.zeros(0, dtype=np.int64)
    return _Merger(np.ascontiguousarray(x, dtype=np.float32), floor, photo).run()


# ------------------------------------------------------------------ the split and the statistics


def fit_mask(identity: np.ndarray, seed: int) -> np.ndarray:
    """True for faces of the fit half: half of the sorted identity names, permuted by ``seed``."""
    names = np.unique(identity)
    order = np.random.default_rng(seed).permutation(len(names))
    return np.isin(identity, names[order[: len(names) // 2]])


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval of ``k`` successes in ``n`` trials (95% by default)."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def paired_bootstrap(
    num_a: np.ndarray,
    den_a: np.ndarray,
    num_b: np.ndarray,
    den_b: np.ndarray,
    n_boot: int = 10_000,
    seed: int = 0,
) -> dict[str, float]:
    """Difference ``b - a`` of two ratios sum(num)/sum(den) over the same faces, resampled in pairs."""
    n = len(num_a)
    arrays = [np.asarray(v, dtype=np.float64) for v in (num_a, den_a, num_b, den_b)]

    def ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
        return np.asarray(num / np.maximum(den, 1.0))

    point = float(
        arrays[2].sum() / max(arrays[3].sum(), 1.0) - arrays[0].sum() / max(arrays[1].sum(), 1.0)
    )
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    chunk = 500
    for start in range(0, n_boot, chunk):
        idx = rng.integers(0, n, size=(min(chunk, n_boot - start), n))
        sums = [a[idx].sum(axis=1) for a in arrays]
        diffs[start : start + len(idx)] = ratio(sums[2], sums[3]) - ratio(sums[0], sums[1])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {'diff': point, 'lo': float(lo), 'hi': float(hi), 'resamples': n_boot, 'faces': n}


# ------------------------------------------------------------------ library persons and assignment


@dataclass(frozen=True)
class Persons:
    """Library groups of at least ``MIN_PERSON`` faces: member rows and majority identity code."""

    members: list[np.ndarray]
    identity: np.ndarray


def library_persons(
    x: np.ndarray, identity: np.ndarray, floor: float, min_person: int = MIN_PERSON
) -> Persons:
    labels = merge_average(x, floor)
    order = np.argsort(labels, kind='stable')
    bounds = np.flatnonzero(np.diff(labels[order])) + 1
    members = [m for m in np.split(order, bounds) if len(m) >= min_person]
    major = np.array([np.bincount(identity[m]).argmax() for m in members], dtype=np.int64)
    return Persons(members, major)


def reference_rows(x: np.ndarray, rows: np.ndarray, limit: int | None) -> np.ndarray:
    """At most ``limit`` rows of a group: farthest-first from the face nearest the group mean."""
    if limit is None or len(rows) <= limit:
        return rows
    sub = x[rows]
    chosen = [int(np.argmax(sub @ sub.mean(axis=0)))]
    nearest = sub @ sub[chosen[0]]
    while len(chosen) < limit:
        nxt = int(np.argmin(nearest))
        chosen.append(nxt)
        nearest = np.maximum(nearest, sub @ sub[nxt])
    return np.asarray(rows[np.array(chosen)])


def best_person(
    x_new: np.ndarray, x_lib: np.ndarray, persons: Persons, limit: int | None, chunk: int = 2048
) -> tuple[np.ndarray, np.ndarray]:
    """Best person and its score (best cosine over the person's reference faces) for every new face."""
    refs = [reference_rows(x_lib, m, limit) for m in persons.members]
    ref_x = x_lib[np.concatenate(refs)]
    starts = np.cumsum([0] + [len(r) for r in refs[:-1]])
    person = np.empty(len(x_new), dtype=np.int64)
    score = np.empty(len(x_new), dtype=np.float32)
    for lo in range(0, len(x_new), chunk):
        per = np.maximum.reduceat(x_new[lo : lo + chunk] @ ref_x.T, starts, axis=1)
        person[lo : lo + chunk] = per.argmax(axis=1)
        score[lo : lo + chunk] = per.max(axis=1)
    return person, score


def score_assignments(
    auto: np.ndarray, question: np.ndarray, correct: np.ndarray, eligible: np.ndarray
) -> dict[str, Any]:
    """Precision, recall and questions of one assignment run; every rate with its count and interval."""
    n_auto, ok_auto = int(auto.sum()), int((auto & correct).sum())
    n_elig = int(eligible.sum())
    ok_reviewed = int(((auto | question) & correct).sum())
    n_q = int(question.sum())
    return {
        'new_faces': len(auto),
        'automatic': n_auto,
        'automatic_correct': ok_auto,
        'precision': ok_auto / n_auto if n_auto else None,
        'precision_wilson95': wilson(ok_auto, n_auto),
        'eligible': n_elig,
        'recall_automatic': ok_auto / n_elig if n_elig else None,
        'recall_automatic_wilson95': wilson(ok_auto, n_elig),
        'recall_reviewed': ok_reviewed / n_elig if n_elig else None,
        'recall_reviewed_wilson95': wilson(ok_reviewed, n_elig),
        'questions': n_q,
        'questions_answered_yes': int((question & correct).sum()),
    }


def meets_bar(row: dict[str, Any]) -> bool:
    """The registered bar on one score row: precision with its lower bound, and recall after review."""
    if not row['automatic'] or not row['eligible']:
        return False
    return bool(
        row['precision'] >= PRECISION_BAR
        and row['precision_wilson95'][0] >= PRECISION_LOWER_BAR
        and row['recall_reviewed'] >= RECALL_BAR
    )


def assignment_faces(
    x: np.ndarray,
    identity: np.ndarray,
    seed: int,
    auto: float,
    review: float,
    limits: tuple[int | None, ...] = LIMITS,
) -> dict[int | None, dict[str, np.ndarray]]:
    """Per limit, the per-new-face outcome arrays of the assignment protocol on one half.

    Faces are permuted by ``seed``; the first ``LIBRARY_SHARE`` are the library, the rest the new faces
    (kept in row order so two models see the same faces in the same order).
    """
    perm = np.random.default_rng(seed).permutation(len(x))
    cut = int(len(x) * LIBRARY_SHARE)
    lib, new = np.sort(perm[:cut]), np.sort(perm[cut:])
    persons = library_persons(x[lib], identity[lib], auto)
    out: dict[int | None, dict[str, np.ndarray]] = {}
    for limit in limits:
        if not persons.members:
            out[limit] = _no_persons(len(new))
            continue
        who, score = best_person(x[new], x[lib], persons, limit)
        is_auto = score >= auto
        is_q = (score >= min(review, auto)) & ~is_auto
        out[limit] = {
            'auto': is_auto,
            'question': is_q,
            'correct': identity[new] == persons.identity[who],
            'eligible': np.isin(identity[new], persons.identity),
        }
    return out


def _no_persons(n: int) -> dict[str, np.ndarray]:
    zero = np.zeros(n, dtype=bool)
    return {'auto': zero, 'question': zero, 'correct': zero, 'eligible': zero}


def half_report(
    x: np.ndarray,
    identity: np.ndarray,
    seed: int,
    auto: float,
    review: float,
    limits: tuple[int | None, ...] = LIMITS,
) -> dict[str, Any]:
    faces = assignment_faces(x, identity, seed, auto, review, limits)
    return {
        'auto_cosine': auto,
        'review_cosine': review,
        'faces': len(x),
        'identities': len(np.unique(identity)),
        'by_limit': {
            ('all' if lim is None else str(lim)): score_assignments(**arr)
            for lim, arr in faces.items()
        },
        'batch_one_shot': sc.identity_report(identity, merge_average(x, auto)),
    }


def fit_automatic(x: np.ndarray, identity: np.ndarray, seed: int) -> dict[str, Any]:
    """Lowest grid cosine whose automatic precision (and Wilson lower bound) meets the bar on the fit half."""
    rows = []
    chosen = None
    for auto in GRID:
        rep = half_report(x, identity, seed, auto, REVIEW, (FIT_LIMIT,))['by_limit'][str(FIT_LIMIT)]
        ok = bool(
            rep['automatic']
            and rep['precision'] >= PRECISION_BAR
            and rep['precision_wilson95'][0] >= PRECISION_LOWER_BAR
        )
        rows.append({'auto_cosine': auto, 'ok': ok, **rep})
        if ok and chosen is None:
            chosen = auto
    return {'grid': rows, 'fitted_auto_cosine': chosen}


# ------------------------------------------------------------------ the owner's library: counts only


def band_counts(x: np.ndarray, auto: float = AUTO, review: float = REVIEW) -> dict[str, int]:
    """Faces, groups and faces in groups that a question could join, from vectors alone (no names, no paths)."""
    top = merge_average(x, auto)
    low = merge_average(x, review)
    n_top = int(top.max()) + 1 if len(top) else 0
    n_low = int(low.max()) + 1 if len(low) else 0
    joined = np.bincount(low, minlength=n_low)[low]
    top_size = np.bincount(top, minlength=n_top)[top]
    in_band = joined > top_size
    return {
        'faces': len(x),
        'groups_at_auto': n_top,
        'groups_of_3_or_more': int((np.bincount(top, minlength=n_top) >= MIN_PERSON).sum()),
        'groups_at_review': n_low,
        'faces_in_question_band_groups': int(in_band.sum()),
        'question_merges': int(len(np.unique(top[in_band])) - len(np.unique(low[in_band]))),
    }


# ------------------------------------------------------------------ the run


def pooled_faces(eval_dir: Path) -> ds.Pooled:
    return ds.pool({n: ds.load_set(eval_dir, n) for n in ds.SETS})


def run(eval_dir: Path, out_dir: Path, seed: int = 0) -> int:
    """Fit on one half, score on the other; write ``heldout.json`` and the per-face arrays of the test half."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pooled = pooled_faces(eval_dir)
    codes = np.unique(pooled.identity, return_inverse=True)[1].astype(np.int64)
    fit = fit_mask(pooled.identity, seed)
    assert not set(pooled.identity[fit]) & set(pooled.identity[~fit])
    x_fit, id_fit, x_test, id_test = pooled.emb[fit], codes[fit], pooled.emb[~fit], codes[~fit]

    fitted = fit_automatic(x_fit, id_fit, seed)
    result: dict[str, Any] = {
        'seed': seed,
        'faces_fit': len(x_fit),
        'faces_test': len(x_test),
        'identities_fit': len(np.unique(id_fit)),
        'identities_test': len(np.unique(id_test)),
        'fit': fitted,
        'test_registered': half_report(x_test, id_test, seed, AUTO, REVIEW),
    }
    fitted_auto = fitted['fitted_auto_cosine']
    if fitted_auto is not None and fitted_auto != AUTO:
        result['test_fitted'] = half_report(x_test, id_test, seed, fitted_auto, REVIEW)
    registered = result['test_registered']['by_limit']
    result['bar'] = {k: meets_bar(v) for k, v in registered.items()}
    n_auto = min(v['automatic'] for v in registered.values())
    result['stop_fewer_than_2000_automatic'] = n_auto < MIN_AUTOMATIC
    (out_dir / 'heldout.json').write_text(json.dumps(result, indent=1, default=float))
    faces = assignment_faces(x_test, id_test, seed, AUTO, REVIEW)
    flat: dict[str, Any] = {
        f'{k if k is not None else "all"}__{name}': v
        for k, arr in faces.items()
        for name, v in arr.items()
    }
    np.savez_compressed(out_dir / 'test_faces.npz', **flat)
    print(json.dumps(result['bar']), 'automatic (min over limits):', n_auto, file=sys.stderr)
    return 3 if result['stop_fewer_than_2000_automatic'] else 0


def compare(dir_a: Path, dir_b: Path) -> dict[str, Any]:
    """Paired bootstrap of b minus a in precision and recall (after review) per reference-face limit."""
    a, b = np.load(dir_a / 'test_faces.npz'), np.load(dir_b / 'test_faces.npz')
    out: dict[str, Any] = {}
    for lim in ('10', '20', 'all'):
        aa = {n: a[f'{lim}__{n}'] for n in ('auto', 'question', 'correct', 'eligible')}
        bb = {n: b[f'{lim}__{n}'] for n in ('auto', 'question', 'correct', 'eligible')}
        out[lim] = {
            'precision': paired_bootstrap(
                aa['auto'] & aa['correct'], aa['auto'], bb['auto'] & bb['correct'], bb['auto']
            ),
            'recall_reviewed': paired_bootstrap(
                (aa['auto'] | aa['question']) & aa['correct'],
                aa['eligible'],
                (bb['auto'] | bb['question']) & bb['correct'],
                bb['eligible'],
            ),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p_run = sub.add_parser('run')
    p_run.add_argument('eval_dir', type=Path)
    p_run.add_argument('out_dir', type=Path)
    p_run.add_argument('--seed', type=int, default=0)
    p_cmp = sub.add_parser('compare')
    p_cmp.add_argument('dir_a', type=Path)
    p_cmp.add_argument('dir_b', type=Path)
    p_lib = sub.add_parser('library')
    p_lib.add_argument('npz', type=Path)
    p_lib.add_argument('out', type=Path)
    args = ap.parse_args()
    if args.cmd == 'run':
        return run(args.eval_dir, args.out_dir, args.seed)
    if args.cmd == 'compare':
        print(json.dumps(compare(args.dir_a, args.dir_b), indent=1))
        return 0
    z = np.load(args.npz)
    emb = z['emb'].astype(np.float32)
    emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)
    args.out.write_text(json.dumps(band_counts(emb), indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
