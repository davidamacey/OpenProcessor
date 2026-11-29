"""Pet re-identification scoring (run RQ3 of chapter 10): grouping, the cut, the stranger test, the retrieval numbers.

    python -I scripts/research/pet_reid/score.py run --crops <crops.jsonl> --vectors <dir> --out <dir> [--seeds 0 1 2 3 4]

The protocol is registered in ``docs/research/pet_reid_eval.md``; this module is that protocol. CPU only. Vectors are
``<dir>/<set>__<arm>__<variant>.npy`` from ``embed.py`` (one unit-norm row per row of ``crops.jsonl`` of that set).

Method: the face method of chapter 3 run R1 (``scripts/research/face_grouping``): merge-only average linkage over cosine
(scipy ``linkage``/``fcluster``, the same partition as the product's merge), one cut fitted on tune identities, scored on
held-out identities by pairwise precision and recall over all pairs. Documentation: scipy.cluster.hierarchy.linkage and
fcluster; scikit-learn AgglomerativeClustering (linkage='average', metric='cosine') is the same method.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.research.face_grouping import grouping as gp
from scripts.research.face_grouping.heldout import fit_mask, wilson


if TYPE_CHECKING:
    from collections.abc import Sequence

GRID = tuple(round(0.05 * i, 2) for i in range(1, 20))
RECALL_TARGET = 0.70
PRECISION_BAR = 0.95
STRANGER_BAR = 1.0
SEEDS = (0, 1, 2, 3, 4)
STRANGER_DRAWS = 20
N_PETS = 5
N_STRANGERS = 500
MIN_PET_PHOTOS = 4
BOOTSTRAP = 2000
WORST = 20


# ------------------------------------------------------------------ pairwise metric


class PairCounts(NamedTuple):
    tp: int
    same_group: int
    same_animal: int


def _pairs(counts: np.ndarray) -> int:
    c = counts.astype(np.int64)
    return int((c * (c - 1) // 2).sum())


def pair_counts(truth: np.ndarray, labels: np.ndarray) -> PairCounts:
    """Pairs of crops in one group (``same_group``), of one animal (``same_animal``) and both (``tp``)."""
    t = np.unique(truth, return_inverse=True)[1].astype(np.int64)
    g = np.unique(labels, return_inverse=True)[1].astype(np.int64)
    both = np.unique(g * (int(t.max()) + 1 if len(t) else 1) + t, return_counts=True)[1]
    return PairCounts(_pairs(both), _pairs(np.bincount(g)), _pairs(np.bincount(t)))


def precision_recall(c: PairCounts) -> tuple[float | None, float | None]:
    return (
        c.tp / c.same_group if c.same_group else None,
        c.tp / c.same_animal if c.same_animal else None,
    )


# ------------------------------------------------------------------ the split and the cut


def split_identities(names: Sequence[str], seed: int) -> tuple[set[str], set[str]]:
    """Tune and held-out identity names: the sorted unique names, permuted by ``seed``, cut in half.

    Made from names alone, so every arm and every dropped photo sees the same two halves.
    """
    arr = np.asarray(list(names))
    mask = fit_mask(arr, seed)
    return set(arr[mask].tolist()), set(arr[~mask].tolist())


def tree_for(x: np.ndarray) -> np.ndarray:
    return gp.linkage_tree(x, 'average')


def cut_at(tree: np.ndarray, floor: float) -> np.ndarray:
    return gp.cut_tree(tree, floor)


def fit_cut(
    x: np.ndarray,
    identity: np.ndarray,
    grid: Sequence[float] = GRID,
    recall_target: float = RECALL_TARGET,
) -> float | None:
    """The highest cosine floor whose pairwise recall is at least ``recall_target`` (best precision at that recall)."""
    if len(x) < 2:
        return None
    tree = tree_for(x)
    for floor in sorted(grid, reverse=True):
        _, recall = precision_recall(pair_counts(identity, cut_at(tree, floor)))
        if recall is not None and recall >= recall_target:
            return float(floor)
    return None


def evaluate_arms(
    identity: np.ndarray, vectors: dict[str, np.ndarray], seed: int
) -> dict[str, dict[str, Any]]:
    """Fit the cut on the tune half and score the held-out half, for every arm on the same identities."""
    tune, held = split_identities(identity.tolist(), seed)
    tune_mask = np.isin(identity, list(tune))
    held_mask = ~tune_mask
    out: dict[str, dict[str, Any]] = {}
    for arm, x in vectors.items():
        cut = fit_cut(x[tune_mask], identity[tune_mask])
        row: dict[str, Any] = {
            'seed': seed,
            'cut': cut,
            'test_identities': sorted(held),
            'test_crops': int(held_mask.sum()),
            'tune_crops': int(tune_mask.sum()),
        }
        if cut is not None and held_mask.sum() > 1:
            labels = cut_at(tree_for(x[held_mask]), cut)
            counts = pair_counts(identity[held_mask], labels)
            precision, recall = precision_recall(counts)
            row.update(test_counts=counts._asdict(), test_precision=precision, test_recall=recall)
        out[arm] = row
    return out


def pooled_pairs(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Held-out pair counts summed over seeds, with the Wilson interval (optimistic: pairs are not independent)."""
    scored = [r for r in rows if 'test_counts' in r]
    tp = sum(r['test_counts']['tp'] for r in scored)
    sg = sum(r['test_counts']['same_group'] for r in scored)
    sa = sum(r['test_counts']['same_animal'] for r in scored)
    return {
        'seeds_scored': len(scored),
        'seeds_without_cut': len(rows) - len(scored),
        'pairs_tp': tp,
        'pairs_same_group': sg,
        'pairs_same_animal': sa,
        'precision': tp / sg if sg else None,
        'precision_wilson95': wilson(tp, sg) if sg else None,
        'recall': tp / sa if sa else None,
        'recall_wilson95': wilson(tp, sa) if sa else None,
        'precision_by_seed': [r.get('test_precision') for r in rows],
        'recall_by_seed': [r.get('test_recall') for r in rows],
        'cuts': [r['cut'] for r in rows],
    }


# ------------------------------------------------------------------ retrieval, for information


def retrieval_scores(
    x: np.ndarray, identity: np.ndarray, chunk: int = 512
) -> tuple[np.ndarray, np.ndarray]:
    """Rank-1 hit (0 or 1) and average precision of every query: a crop with another crop of its animal.

    Leave-one-out: the gallery is every other crop.
    """
    ident = np.unique(identity, return_inverse=True)[1]
    sizes = np.bincount(ident)
    queries = np.flatnonzero(sizes[ident] > 1)
    top1 = np.zeros(len(queries), dtype=np.int64)
    ap = np.zeros(len(queries), dtype=np.float64)
    xf = np.asarray(x, dtype=np.float32)
    for lo in range(0, len(queries), chunk):
        q = queries[lo : lo + chunk]
        sim = xf[q] @ xf.T
        sim[np.arange(len(q)), q] = -np.inf
        order = np.argsort(-sim, axis=1, kind='stable')[:, :-1]
        rel = ident[order] == ident[q][:, None]
        top1[lo : lo + len(q)] = rel[:, 0]
        ranks = np.arange(1, rel.shape[1] + 1)
        prec = np.cumsum(rel, axis=1) / ranks
        ap[lo : lo + len(q)] = (prec * rel).sum(axis=1) / (sizes[ident[q]] - 1)
    return top1, ap


def bootstrap_mean(values: np.ndarray, resamples: int = BOOTSTRAP, seed: int = 0) -> dict[str, Any]:
    v = np.asarray(values, dtype=np.float64)
    if len(v) == 0:
        return {'n': 0, 'mean': None, 'lo': None, 'hi': None}
    rng = np.random.default_rng(seed)
    means = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(resamples)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {'n': len(v), 'mean': float(v.mean()), 'lo': float(lo), 'hi': float(hi)}


# ------------------------------------------------------------------ the stranger test


class Pool(NamedTuple):
    pets: list[str]
    rows: np.ndarray


def stranger_pool(
    identity: np.ndarray,
    rng: np.random.Generator,
    n_pets: int = N_PETS,
    n_strangers: int = N_STRANGERS,
    min_pet_photos: int = MIN_PET_PHOTOS,
) -> Pool:
    """``n_pets`` pets with all their crops, among other animals with 1 to 3 crops each."""
    names, counts = np.unique(identity, return_counts=True)
    eligible = names[counts >= min_pet_photos]
    pets = rng.choice(eligible, size=min(n_pets, len(eligible)), replace=False).tolist()
    others = np.setdiff1d(names, pets)
    chosen = rng.choice(others, size=min(n_strangers, len(others)), replace=False)
    rows = [np.flatnonzero(np.isin(identity, pets))]
    for name in chosen:
        mine = np.flatnonzero(identity == name)
        rows.append(rng.choice(mine, size=min(len(mine), int(rng.integers(1, 4))), replace=False))
    return Pool(pets, np.sort(np.concatenate(rows)))


def stranger_count(identity: np.ndarray, groups: np.ndarray, pets: Sequence[str]) -> dict[str, int]:
    """Strangers in the group that holds most of each pet's crops, summed over the pets."""
    pet_photos = strangers = group_photos = 0
    for pet in pets:
        mine = identity == pet
        label = Counter(groups[mine].tolist()).most_common()
        top = max(n for _, n in label)
        home = min(g for g, n in label if n == top)
        in_group = groups == home
        pet_photos += int(mine.sum())
        group_photos += int(in_group.sum())
        strangers += int((in_group & ~mine).sum())
    return {'pet_photos': pet_photos, 'strangers_joined': strangers, 'group_photos': group_photos}


def stranger_test(
    x: np.ndarray, identity: np.ndarray, cut: float | None, seed: int, draws: int = STRANGER_DRAWS
) -> dict[str, Any]:
    """The stranger test on one held-out half at the fitted cut; counts pooled over ``draws`` draws."""
    if cut is None:
        return {'state': 'no cut'}
    names, counts = np.unique(identity, return_counts=True)
    if int((counts >= MIN_PET_PHOTOS).sum()) < N_PETS:
        return {'state': f'fewer than {N_PETS} pets with {MIN_PET_PHOTOS} crops'}
    rng = np.random.default_rng(seed)
    total: Counter[str] = Counter()
    pool_sizes: list[int] = []
    for _ in range(draws):
        pool = stranger_pool(identity, rng)
        labels = cut_at(tree_for(x[pool.rows]), cut)
        total.update(stranger_count(identity[pool.rows], labels, pool.pets))
        pool_sizes.append(len(pool.rows))
    per_pet = 100 * total['strangers_joined'] / total['pet_photos']
    per_group = 100 * total['strangers_joined'] / max(total['group_photos'], 1)
    return {
        'state': 'scored',
        'draws': draws,
        'pool_crops_mean': float(np.mean(pool_sizes)),
        'identities_available': len(names),
        **total,
        'strangers_per_100_pet_crops': per_pet,
        'strangers_per_100_group_crops': per_group,
    }


# ------------------------------------------------------------------ arm C's training identities


_SPLIT_NAME = re.compile(r'(split|train|identit|held.?out|test.?ids)', re.IGNORECASE)
_SPLIT_SUFFIX = ('.json', '.jsonl', '.csv', '.txt', '.tsv', '.parquet', '.yaml', '.yml')


def find_training_split(files: Sequence[str]) -> str | None:
    """A repository file that could name arm C's training identities, or None.

    Matches a data-file suffix and a split-like name; ``README.md`` and ``metrics.json`` (counts only) are not splits.
    """
    for name in sorted(files):
        base = name.rsplit('/', 1)[-1]
        if base in ('README.md', 'metrics.json'):
            continue
        if base.lower().endswith(_SPLIT_SUFFIX) and _SPLIT_NAME.search(name):
            return name
    return None


# ------------------------------------------------------------------ worst merges (for the eye only)


def worst_merges(
    x: np.ndarray, identity: np.ndarray, labels: np.ndarray, n: int = WORST
) -> list[tuple[int, int, float]]:
    """The ``n`` pairs of different animals in one group with the highest cosine: ``(row_i, row_j, cosine)``."""
    found: list[tuple[int, int, float]] = []
    for g in np.unique(labels):
        rows = np.flatnonzero(labels == g)
        if len(rows) < 2:
            continue
        sim = x[rows] @ x[rows].T
        i, j = np.triu_indices(len(rows), 1)
        diff = identity[rows[i]] != identity[rows[j]]
        if diff.any():
            top = np.argsort(-sim[i[diff], j[diff]])[:n]
            found += [
                (int(rows[i[diff][k]]), int(rows[j[diff][k]]), float(sim[i[diff][k], j[diff][k]]))
                for k in top
            ]
    return sorted(found, key=lambda t: -t[2])[:n]


def contact_sheet(
    rows: Sequence[dict[str, Any]], pairs: Sequence[tuple[int, int, float]], out: Path
) -> None:
    """One picture of the worst merges, a pair per row (the crops as the arm saw them, letterboxed to 160 px)."""
    from PIL import Image

    from scripts.research.pet_reid import crops

    cell = 160
    sheet = Image.new('RGB', (2 * cell, max(len(pairs), 1) * cell), (255, 255, 255))
    for r, (i, j, _) in enumerate(pairs):
        for c, idx in enumerate((i, j)):
            sheet.paste(
                Image.fromarray(crops.letterbox_square(crops.open_crop(rows[idx]), cell)),
                (c * cell, r * cell),
            )
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)


# ------------------------------------------------------------------ the bar


def meets_bar(pooled: dict[str, Any], stranger: dict[str, Any]) -> bool:
    """The registered bar on one arm and set: pairwise precision and recall, and the stranger rate."""
    if pooled.get('precision') is None or pooled.get('recall') is None:
        return False
    if stranger.get('state') != 'scored':
        return False
    return bool(
        pooled['precision'] >= PRECISION_BAR
        and pooled['recall'] >= RECALL_TARGET
        and stranger['strangers_per_100_pet_crops'] <= STRANGER_BAR
    )


# ------------------------------------------------------------------ the run


@dataclass(frozen=True)
class RunKey:
    set_name: str
    arm: str
    variant: str


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]


def vector_keys(vectors: Path) -> list[RunKey]:
    keys = []
    for f in sorted(vectors.glob('*__*__*.npy')):
        set_name, arm, variant = f.stem.split('__')
        keys.append(RunKey(set_name, arm, variant))
    return keys


def score_set(
    rows: list[dict[str, Any]],
    vectors: Path,
    key_list: list[RunKey],
    seeds: Sequence[int],
    out: Path,
) -> dict[str, Any]:
    from scripts.research.pet_reid import crops

    spec = crops.SETS[key_list[0].set_name]
    identity = np.array([r['identity'] for r in rows])
    results: dict[str, Any] = {
        'set': key_list[0].set_name,
        'species': spec.species,
        'kind': spec.kind,
        'use': spec.use,
        'crops': len(rows),
        'identities': len(np.unique(identity)),
        'arms': {},
    }
    for key in key_list:
        x = np.load(vectors / f'{key.set_name}__{key.arm}__{key.variant}.npy').astype(np.float32)
        per_seed: list[dict[str, Any]] = []
        strangers: Counter[str] = Counter()
        top1s: list[np.ndarray] = []
        aps: list[np.ndarray] = []
        stranger_by_seed: list[dict[str, Any]] = []
        for seed in seeds:
            res = evaluate_arms(identity, {key.arm: x}, seed)[key.arm]
            per_seed.append(res)
            held = ~np.isin(identity, list(split_identities(identity.tolist(), seed)[0]))
            t1, ap = retrieval_scores(x[held], identity[held])
            top1s.append(t1)
            aps.append(ap)
            st = stranger_test(x[held], identity[held], res['cut'], seed)
            stranger_by_seed.append(st)
            if st.get('state') == 'scored':
                strangers.update(
                    {k: st[k] for k in ('pet_photos', 'strangers_joined', 'group_photos')}
                )
            if seed == seeds[0] and res['cut'] is not None:
                labels = cut_at(tree_for(x[held]), res['cut'])
                held_rows = [r for r, h in zip(rows, held, strict=True) if h]
                pairs = worst_merges(x[held], identity[held], labels)
                contact_sheet(
                    held_rows, pairs, out / f'worst_{key.set_name}__{key.arm}__{key.variant}.png'
                )
        pooled = pooled_pairs(per_seed)
        stranger_pooled: dict[str, Any] = (
            {
                'state': 'scored',
                **strangers,
                'strangers_per_100_pet_crops': 100
                * strangers['strangers_joined']
                / strangers['pet_photos'],
                'strangers_per_100_group_crops': 100
                * strangers['strangers_joined']
                / max(strangers['group_photos'], 1),
            }
            if strangers['pet_photos']
            else {'state': 'not scored', 'by_seed': [s.get('state') for s in stranger_by_seed]}
        )
        valid = key.arm not in spec.trained_by
        results['arms'][f'{key.arm}__{key.variant}'] = {
            'valid_test_of_arm': valid,
            'validity_note': None
            if valid
            else 'the arm trained on this set; its card lists no split',
            'pairwise': pooled,
            'stranger': stranger_pooled,
            'rank1': bootstrap_mean(np.concatenate(top1s)),
            'mAP': bootstrap_mean(np.concatenate(aps)),
            'bar_applies': spec.kind == 'whole_animal',
            'bar_met': meets_bar(pooled, stranger_pooled) if spec.kind == 'whole_animal' else None,
        }
    return results


def run(crops_path: Path, vectors: Path, out: Path, seeds: Sequence[int]) -> int:
    out.mkdir(parents=True, exist_ok=True)
    all_rows = read_rows(crops_path)
    by_set: dict[str, list[dict[str, Any]]] = {}
    for r in all_rows:
        by_set.setdefault(r['set'], []).append(r)
    keys = vector_keys(vectors)
    report: dict[str, Any] = {'seeds': list(seeds), 'sets': {}}
    for set_name, rows in by_set.items():
        mine = [k for k in keys if k.set_name == set_name]
        if mine:
            report['sets'][set_name] = score_set(rows, vectors, mine, seeds, out)
    (out / 'results.json').write_text(json.dumps(report, indent=1, default=float), encoding='utf-8')
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run', help='score every vector file in a folder')
    r.add_argument('--crops', type=Path, required=True)
    r.add_argument('--vectors', type=Path, required=True)
    r.add_argument('--out', type=Path, required=True)
    r.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    a = ap.parse_args()
    return run(a.crops, a.vectors, a.out, a.seeds)


if __name__ == '__main__':
    raise SystemExit(main())
