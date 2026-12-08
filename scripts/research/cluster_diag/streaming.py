"""Late arrivals: assign a new crop to an existing cluster of its own detector class, or abstain.

A seeded share of the source images is held back. The rest are clustered inside each detector
class at the product cut. Each held-back crop goes to the nearest cluster of its own key by
centroid, by best member or by mean member distance, and abstains when that distance is above
the cut or the margin to the second-nearest cluster is too small. The margin is chosen on the
arrivals of one half of the images and the accepted assignments are scored on the other half.

The second half of the module is the three ways of updating a growing project's clusters that
``growth_replay`` compares: ``refit_and_carry`` (everything is fitted again, identities carried
over and anchored ones pinned), ``place`` (grow only: a new object joins the nearest cluster inside
that cluster's own cut or opens one) and ``tidy`` (grow, then fit again the objects in clusters
nobody has looked at).
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Any

import numpy as np

from scripts.bench.parity_metrics import adjusted_rand_index
from scripts.research.cluster_diag import class_prior as cp
from src.domain.group_lineage import match_groups
from src.utils.class_names import normalize_class_name


if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Sequence

    from numpy.typing import NDArray

    Floats = NDArray[np.floating[Any]]
    Ints = NDArray[np.integer[Any]]
    Mask = NDArray[np.bool_]

METHODS = ('centroid', 'best_member', 'mean_member')
MARGINS = (0.0, 0.01, 0.02, 0.05, 0.1)
PRECISION_BAR = 0.95
ARRIVAL_SHARE = 0.2
SEEDS = (20261029, 1, 2, 3, 4)
GROW_FACTORS = (1.0, 1.25, 1.5, 2.0, 3.0)
RADIUS_PRIOR = 5
PLACE_CHUNK = 256


def late_groups(groups: Iterable[str], share: float, seed: int) -> set[str]:
    """The seeded ``share`` of the distinct groups (images) that arrive late.

    The ranking has its own namespace, so it is independent of the calibration/held-out split
    that ranks the same images by the same seed.
    """
    ranked = sorted(
        set(groups), key=lambda g: hashlib.sha256(f'late:{seed}:{g}'.encode()).hexdigest()
    )
    return set(ranked[: round(len(ranked) * share)])


def cluster_distances(x: Floats, members: Floats, method: str) -> float:
    """Distance from one unit vector to a cluster's unit member vectors."""
    sims = members @ x
    if method == 'best_member':
        return float(1.0 - sims.max())
    if method == 'mean_member':
        return float(1.0 - sims.mean())
    centroid = members.mean(0)
    return float(1.0 - x @ centroid / np.linalg.norm(centroid))


def assign(
    x: Floats, clusters: dict[int, Floats], method: str, cut: float, margin: float
) -> int | None:
    """The nearest cluster of ``clusters`` or None: abstain above ``cut`` or inside ``margin``."""
    if not clusters:
        return None
    dist = sorted((cluster_distances(x, m, method), cid) for cid, m in clusters.items())
    if dist[0][0] > cut:
        return None
    if len(dist) > 1 and dist[1][0] - dist[0][0] < margin:
        return None
    return dist[0][1]


def key_clusters(
    vectors: Floats, keys: Any, part: Ints, base: Mask
) -> dict[str, dict[int, Floats]]:
    """``{key: {cluster id: member vectors}}`` over the base crops."""
    members: dict[str, dict[int, list[Floats]]] = {}
    for row in np.nonzero(base)[0]:
        members.setdefault(str(keys[row]), {}).setdefault(int(part[row]), []).append(vectors[row])
    return {k: {c: np.stack(v) for c, v in d.items()} for k, d in members.items()}


def plurality(labels: Sequence[str]) -> str | None:
    """Most common label (ties broken alphabetically), None if there are none."""
    if not labels:
        return None
    counts: dict[str, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    return max(sorted(counts), key=lambda c: counts[c])


def score_arrivals(
    assigned: dict[int, int | None],
    truth_of: dict[int, str],
    cluster_labels: dict[int, str | None],
    nameable: set[int] | None = None,
) -> dict[str, Any]:
    """Accepted share and the share of accepted arrivals matching their cluster's plurality.

    ``nameable`` are the arrivals whose label is a class the detector can output; their
    precision is reported on its own, since an open-set arrival can never match a cluster that
    the detector's class decided.
    """
    total = len(assigned)
    accepted = {r: c for r, c in assigned.items() if c is not None}
    judged = [(r, c) for r, c in accepted.items() if cluster_labels.get(c) is not None]
    hits = sum(truth_of[r] == cluster_labels[c] for r, c in judged)
    known = [(r, c) for r, c in judged if nameable is None or r in nameable]
    known_hits = sum(truth_of[r] == cluster_labels[c] for r, c in known)
    return {
        'judged_nameable': len(known),
        'label_precision_nameable': known_hits / len(known) if known else None,
        'arrivals': total,
        'accepted': len(accepted),
        'abstain_share': 1 - len(accepted) / total if total else None,
        'judged': len(judged),
        'label_precision': hits / len(judged) if judged else None,
    }


def choose_margin(
    table: dict[float, dict[str, Any]], bar: float = PRECISION_BAR, min_judged: int = 10
) -> float | None:
    """The smallest margin whose accepted precision reaches ``bar`` on enough judged arrivals."""
    for margin in sorted(table):
        row = table[margin]
        if row['judged'] >= min_judged and (row['label_precision'] or 0.0) >= bar:
            return margin
    return None


def incremental_vs_refit(
    base_part: Ints, assignment: dict[int, int | None], refit: Ints, base: Mask
) -> dict[str, float]:
    """ARI of the incremental partition against a full refit (abstained arrivals are singletons)."""
    inc = np.array(base_part, dtype=np.int64)
    next_id = int(inc.max()) + 1
    for row in sorted(assignment):
        cid = assignment[row]
        inc[row] = next_id if cid is None else cid
        next_id += cid is None
    return {
        'ari_all_crops': float(adjusted_rand_index(inc, refit)),
        'ari_base_crops': float(adjusted_rand_index(inc[base], refit[base])),
    }


def run_streaming(
    vectors: Floats,
    keys: Any,
    groups_all: Sequence[str],
    labelled: Ints,
    truth: Any,
    first_half_groups: set[str],
    cut: float,
    seed: int,
) -> dict[str, Any]:
    """One seeded late-arrival run: per method, margin chosen on one image half, scored on the other."""
    late = late_groups(groups_all, ARRIVAL_SHARE, seed)
    is_late = np.array([g in late for g in groups_all])
    base = ~is_late
    k_arr = np.asarray(keys)
    base_rows = np.nonzero(base)[0]
    base_part = np.full(len(vectors), -1, dtype=np.int64)
    base_part[base_rows] = cp.WithinKeyClusterer(vectors[base_rows], k_arr[base_rows]).partition(
        cut
    )
    refit = cp.WithinKeyClusterer(vectors, k_arr).partition(cut)
    truth_of = {int(r): normalize_class_name(str(t)) for r, t in zip(labelled, truth, strict=True)}
    key_set = set(k_arr.tolist())
    nameable = {r for r, t in truth_of.items() if t in key_set}
    clusters = key_clusters(vectors, k_arr, base_part, base)
    cluster_label = {
        c: plurality(
            [truth_of[int(r)] for r in np.nonzero(base & (base_part == c))[0] if int(r) in truth_of]
        )
        for c in {int(x) for x in base_part[base_rows]}
    }
    arrivals = [int(r) for r in np.nonzero(is_late)[0]]
    in_first = {r: groups_all[r] in first_half_groups for r in arrivals}
    out: dict[str, Any] = {
        'seed': seed,
        'late_images': len(late),
        'arrivals': len(arrivals),
        'methods': {},
    }
    for method in METHODS:
        per_margin: dict[float, dict[str, Any]] = {}
        for margin in MARGINS:
            asg = {
                r: assign(vectors[r], clusters.get(str(k_arr[r]), {}), method, cut, margin)
                for r in arrivals
            }
            halves = {}
            for half, flag in (('first', True), ('second', False)):
                sub = {r: c for r, c in asg.items() if in_first[r] == flag}
                lab_sub = {r: c for r, c in sub.items() if r in truth_of}
                halves[half] = score_arrivals(lab_sub, truth_of, cluster_label, nameable) | {
                    'abstain_share_all_arrivals': sum(c is None for c in sub.values()) / len(sub)
                    if sub
                    else None
                }
            per_margin[margin] = {'halves': halves, 'assignment': asg}
        folds = {}
        for name, fit_half, test_half in (
            ('fold1_first_to_second', 'first', 'second'),
            ('fold2_second_to_first', 'second', 'first'),
        ):
            chosen = choose_margin({m: v['halves'][fit_half] for m, v in per_margin.items()})
            row: dict[str, Any] = {'margin': chosen}
            if chosen is not None:
                at = per_margin[chosen]
                row['scored'] = at['halves'][test_half]
                row['incremental_vs_refit'] = incremental_vs_refit(
                    base_part, at['assignment'], refit, base
                )
            folds[name] = row
        out['methods'][method] = {
            'margin_table': {str(m): v['halves'] for m, v in per_margin.items()},
            'folds': folds,
        }
    return out


class Prototypes:
    """Cluster means of a growing partition, kept as the sum of each cluster's unit vectors.

    A cluster's mean distance to its centroid is ``1 - |S| / n`` exactly (``S`` the sum, ``n`` the
    member count), so the spread of a cluster needs no member list. Ids are never reused.
    """

    def __init__(self, dim: int, capacity: int = 1024) -> None:
        self.sums = np.zeros((capacity, dim), dtype=np.float64)
        self.unit = np.zeros((capacity, dim), dtype=np.float32)
        self.counts = np.zeros(capacity, dtype=np.int64)
        self.norms = np.zeros(capacity)
        self.alive = np.zeros(capacity, dtype=bool)
        self.size = 0
        self._norm_total = 0.0
        self._count_total = 0

    def _grow(self) -> None:
        for name in ('sums', 'unit', 'counts', 'norms', 'alive'):
            old = getattr(self, name)
            setattr(self, name, np.concatenate([old, np.zeros_like(old)]))

    def _refresh(self, ids: Ints) -> None:
        old_norms = self.norms[ids]
        norms = np.linalg.norm(self.sums[ids], axis=1)
        self._norm_total += float(norms.sum() - old_norms.sum())
        self.norms[ids] = norms
        self.unit[ids] = (self.sums[ids] / np.maximum(norms, 1e-12)[:, None]).astype(np.float32)

    def open(self, member_sum: Floats, count: int) -> int:
        """A new cluster holding ``count`` members whose unit vectors add up to ``member_sum``."""
        if self.size == len(self.counts):
            self._grow()
        cid = self.size
        self.size += 1
        self.sums[cid], self.counts[cid], self.alive[cid] = member_sum, count, True
        self._count_total += count
        self._refresh(np.array([cid]))
        return cid

    def join(self, ids: Ints, x: Floats) -> None:
        """Add the rows of ``x`` to the clusters ``ids`` (one id per row)."""
        np.add.at(self.sums, ids, x)
        np.add.at(self.counts, ids, 1)
        self._count_total += len(ids)
        self._refresh(np.unique(ids))

    def retire(self, ids: Collection[int]) -> None:
        for cid in ids:
            self._norm_total -= float(self.norms[cid])
            self._count_total -= int(self.counts[cid])
            self.alive[cid] = False
            self.counts[cid], self.norms[cid] = 0, 0.0

    def pool_spread(self) -> float:
        """Mean cosine distance of every member to its own cluster's centroid."""
        return 1.0 - self._norm_total / self._count_total if self._count_total else 0.0

    def cut(self, cid: Any, factor: float) -> Any:
        """The own cut of cluster(s) ``cid``: ``factor`` times the spread, shrunk towards the pool's.

        The shrinkage is ``RADIUS_PRIOR`` pseudo-members at the pool spread, so a cluster of one
        still has a cut.
        """
        n = self.counts[cid]
        own = 1.0 - self.norms[cid] / np.maximum(n, 1)
        return factor * (n * own + RADIUS_PRIOR * self.pool_spread()) / (n + RADIUS_PRIOR)

    def nearest(self, x: Floats) -> tuple[Ints, Floats]:
        """Alive cluster with the highest cosine for each row of ``x``, and that cosine."""
        sims = x @ self.unit[: self.size].T
        sims[:, ~self.alive[: self.size]] = -np.inf
        best = sims.argmax(axis=1)
        return best.astype(np.int64), sims[np.arange(len(x)), best]


def prototypes_from_labels(x: Floats, labels: Ints) -> tuple[Prototypes, Ints]:
    """Prototypes of a fitted partition and the id of each row (labels are renumbered in order)."""
    protos = Prototypes(x.shape[1], capacity=max(1024, int(labels.max()) + 1 if len(labels) else 1))
    ids = np.empty(len(labels), dtype=np.int64)
    for label in np.unique(labels):
        rows = np.nonzero(labels == label)[0]
        ids[rows] = protos.open(x[rows].sum(axis=0, dtype=np.float64), len(rows))
    return protos, ids


def place(protos: Prototypes, x: Floats, factor: float, chunk: int = PLACE_CHUNK) -> Ints:
    """Grow only: the cluster id of each new row; nothing already placed moves.

    A row joins its nearest cluster when its cosine distance is within that cluster's own cut,
    else it opens a cluster. Rows go in chunks: inside a chunk the joins are decided against
    the state at its start, and the rows that did not fit are placed one at a time, so they can
    join a cluster opened a moment earlier in the same chunk.
    """
    out = np.empty(len(x), dtype=np.int64)
    for start in range(0, len(x), chunk):
        block = x[start : start + chunk]
        rows = np.arange(len(block))
        if protos.alive.any():
            best, sim = protos.nearest(block)
            fits = 1.0 - sim <= protos.cut(best, factor)
        else:
            best, fits = np.zeros(len(block), dtype=np.int64), np.zeros(len(block), dtype=bool)
        if fits.any():
            protos.join(best[fits], block[fits])
            out[start + rows[fits]] = best[fits]
        for r in rows[~fits]:
            out[start + r] = _place_one(protos, block[r], factor)
    return out


def _place_one(protos: Prototypes, row: Floats, factor: float) -> int:
    if protos.alive.any():
        best, sim = protos.nearest(row[None, :])
        cid = int(best[0])
        if 1.0 - float(sim[0]) <= float(protos.cut(cid, factor)):
            protos.join(np.array([cid]), row[None, :])
            return cid
    return protos.open(row.astype(np.float64), 1)


def tidy(
    protos: Prototypes,
    ids: Ints,
    x: Floats,
    looked: Collection[int],
    fit: Callable[[Floats], Ints],
) -> Ints:
    """Fit again the rows whose cluster nobody has looked at; clusters in ``looked`` keep their rows.

    ``ids`` is the cluster id of each row (negative = not in the pool yet) and the result is the
    same array with the fitted rows in fresh clusters (the old, unlooked ones are retired).
    """
    kept = np.asarray(sorted(looked), dtype=np.int64)
    loose = np.nonzero((ids >= 0) & ~np.isin(ids, kept))[0]
    if not len(loose):
        return ids
    protos.retire({int(c) for c in np.unique(ids[loose])})
    labels = np.asarray(fit(x[loose]), dtype=np.int64)
    out = np.array(ids)
    for label in np.unique(labels):
        members = loose[labels == label]
        out[members] = protos.open(x[members].sum(axis=0, dtype=np.float64), len(members))
    return out


def refit_and_carry(
    prev_uid: Ints, labels: Ints, anchored: Collection[int], next_uid: int
) -> tuple[Ints, int, int]:
    """Everything fitted again: ``(identity of each row, members the pin overrode, next free uid)``.

    ``prev_uid`` is the identity each row had (negative = new this round), ``labels`` the fresh
    fit of every row in the pool (negative = not in the pool). A fitted cluster keeps the identity of
    the old group it overlaps most (``match_groups``, the matcher the product's ``carry_over`` uses);
    then every member of an anchored identity is put back into it, and the number put back is the
    anchored moves (the logic of ``carry_over._pin_anchors``).
    """
    old_groups: dict[int, set[str]] = {}
    for row in np.nonzero(prev_uid >= 0)[0]:
        old_groups.setdefault(int(prev_uid[row]), set()).add(str(row))
    new_groups: dict[int, list[str]] = {}
    for row in np.nonzero(labels >= 0)[0]:
        new_groups.setdefault(int(labels[row]), []).append(str(row))
    result = match_groups(old_groups, new_groups)
    uid_of_label: dict[int, int] = {}
    for label, lineage in result.by_new.items():
        inherited = lineage.inherited
        if inherited is None:
            inherited, next_uid = next_uid, next_uid + 1
        uid_of_label[int(label)] = int(inherited)
    uid = np.full(len(labels), -1, dtype=np.int64)
    for label, mapped in uid_of_label.items():
        uid[labels == label] = mapped
    pinned = 0
    for held in sorted(set(anchored) & set(old_groups)):
        for key in sorted(old_groups[held], key=int):
            item = int(key)
            if uid[item] != held:
                uid[item] = held
                pinned += 1
    return uid, pinned, next_uid
