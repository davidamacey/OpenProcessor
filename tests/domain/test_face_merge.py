"""The promoted merge (src/domain/face_merge.py) against scipy and a slow constrained linkage.

Run R1's research script now calls this merge; before the switch the photo-tag partition was
checked equal to R1's own copy (commit message).

Seeded random unit vectors: equivalence checks of the method, never a quality claim.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.cluster.hierarchy import fcluster, linkage

from src.domain.face_merge import FaceEdges, merge_average, merge_centroids


def _clustered(seed: int, groups: int = 6, per: int = 25, dim: int = 16) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(groups, dim))
    x = np.concatenate([c + 0.9 * rng.normal(size=(per, dim)) for c in centres])
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def _edges(x: np.ndarray, floor: float) -> FaceEdges:
    sim = x @ x.T
    i, j = np.nonzero(np.triu(sim >= floor, k=1))
    return FaceEdges(i.astype(np.int64), j.astype(np.int64), sim[i, j].astype(np.float32))


def _same_partition(a: np.ndarray, b: np.ndarray) -> bool:
    return (
        len(set(zip(a.tolist(), b.tolist(), strict=True)))
        == len(set(a.tolist()))
        == len(set(b.tolist()))
    )


@pytest.mark.parametrize('floor', [0.1, 0.3, 0.45])
@pytest.mark.parametrize('seed', [3, 11])
def test_without_tags_it_equals_scipy_average_linkage_cut_at_one_minus_floor(seed, floor):
    x = _clustered(seed)
    ours = merge_average(x, _edges(x, floor), floor)
    tree = linkage(x.astype(np.float64), method='average', metric='cosine')
    theirs = fcluster(tree, t=1.0 - floor, criterion='distance')
    assert _same_partition(ours, theirs)
    assert len(set(ours.tolist())) > 1


def _naive(x, floor, photo, anchor, refused):
    """Average linkage the slow way: each step merges the best pair of groups that no tag blocks,
    over every pair (a blocked pair stays blocked: tags only grow)."""
    groups = [[r] for r in range(len(x))]
    while True:
        best = None
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                ga, gb = groups[a], groups[b]
                if {photo[r] for r in ga} & {photo[r] for r in gb}:
                    continue
                pa = {anchor[r] for r in ga if r in anchor}
                pb = {anchor[r] for r in gb if r in anchor}
                if pa and pb and pa != pb:
                    continue
                ra = set().union(*(refused.get(r, set()) for r in ga))
                rb = set().union(*(refused.get(r, set()) for r in gb))
                if pa & rb or pb & ra:
                    continue
                avg = float(x[ga].astype(np.float64).sum(0) @ x[gb].astype(np.float64).sum(0))
                avg /= len(ga) * len(gb)
                if avg >= floor and (best is None or avg > best[0]):
                    best = (avg, a, b)
        if best is None:
            break
        _, a, b = best
        groups[a] += groups.pop(b)
    labels = np.empty(len(x), dtype=np.int64)
    for g, rows in enumerate(groups):
        labels[rows] = g
    return labels


@pytest.mark.parametrize('floor', [0.3, 0.45])
@pytest.mark.parametrize('seed', [1, 2])
def test_with_every_tag_it_equals_the_slow_constrained_linkage(seed, floor):
    x = _clustered(5, groups=4, per=12, dim=8)
    rng = np.random.default_rng(seed)
    photo = rng.integers(0, 20, size=len(x)).tolist()
    anchor = {int(r): int(rng.integers(100, 103)) for r in rng.choice(len(x), 6, replace=False)}
    refused = {int(r): {int(rng.integers(100, 103))} for r in rng.choice(len(x), 6, replace=False)}
    ours = merge_average(x, _edges(x, floor), floor, photo=photo, anchor=anchor, refused=refused)
    assert _same_partition(ours, _naive(x, floor, photo, anchor, refused))
    for label in set(ours.tolist()):
        rows = np.flatnonzero(ours == label).tolist()
        assert len({photo[r] for r in rows}) == len(rows)
        assert len({anchor[r] for r in rows if r in anchor}) <= 1


def _pair_of_tight_groups() -> np.ndarray:
    # rows 0-2 and 3-5: two tight groups that would merge at 0.45 (cosine about 0.9 across)
    base = np.array([[1.0, 0.0, 0.0], [0.95, 0.31, 0.0]])
    rng = np.random.default_rng(0)
    rows = [b + 0.02 * rng.normal(size=3) for b in base for _ in range(3)]
    x = np.asarray(rows)
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def test_without_tags_the_two_groups_merge():
    x = _pair_of_tight_groups()
    assert len(set(merge_average(x, _edges(x, 0.45), 0.45).tolist())) == 1


def test_groups_anchored_to_two_persons_never_merge():
    x = _pair_of_tight_groups()
    labels = merge_average(x, _edges(x, 0.45), 0.45, anchor={0: 10, 4: 11})
    assert labels[0] == labels[1] == labels[2]
    assert labels[3] == labels[4] == labels[5]
    assert labels[0] != labels[3]


def test_one_anchor_lets_unanchored_faces_join_its_person():
    x = _pair_of_tight_groups()
    labels = merge_average(x, _edges(x, 0.45), 0.45, anchor={0: 10, 1: 10})
    assert len(set(labels.tolist())) == 1


def test_a_refusal_blocks_the_merge_with_the_refused_person():
    x = _pair_of_tight_groups()
    labels = merge_average(x, _edges(x, 0.45), 0.45, anchor={0: 10}, refused={5: {10}})
    assert labels[5] != labels[0]
    assert labels[0] == labels[1] == labels[2]


def test_a_refusal_of_another_person_does_not_block():
    x = _pair_of_tight_groups()
    labels = merge_average(x, _edges(x, 0.45), 0.45, anchor={0: 10}, refused={5: {99}})
    assert len(set(labels.tolist())) == 1


def test_edges_must_be_written_once_with_i_below_j():
    with pytest.raises(ValueError, match='i < j'):
        FaceEdges(np.array([2]), np.array([1]), np.array([0.9]))


def test_no_rows_no_labels():
    empty = FaceEdges(np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float32))
    assert merge_average(np.zeros((0, 4), np.float32), empty, 0.45).size == 0


# --- the centroid pass over persons ---------------------------------------------------------------


def _persons_at(cosine: float, sizes: tuple[int, int] = (4, 6)) -> tuple[np.ndarray, list[int]]:
    """Two persons as vector sums whose mean vectors are at ``cosine``; a sum's norm is not its size."""
    a = np.zeros(4)
    a[0] = 1.0
    b = np.zeros(4)
    b[0], b[1] = cosine, np.sqrt(1 - cosine**2)
    return np.stack([0.7 * sizes[0] * a, 0.8 * sizes[1] * b]), list(sizes)


def _centroid_edges(sums: np.ndarray, floor: float) -> FaceEdges:
    return _edges((sums / np.linalg.norm(sums, axis=1, keepdims=True)).astype(np.float32), floor)


@pytest.mark.parametrize(('cosine', 'merged'), [(0.51, True), (0.49, False)])
def test_two_persons_merge_when_their_means_reach_the_floor(cosine, merged):
    sums, sizes = _persons_at(cosine)
    labels = merge_centroids(sums, sizes, _centroid_edges(sums, 0.5), 0.5, photos=[{1}, {2}])
    assert bool(labels[0] == labels[1]) is merged


@pytest.mark.parametrize(
    ('photos', 'anchor', 'refused'),
    [
        ([{1, 2}, {2, 3}], {}, {}),  # a photo in both: two faces of one photo
        ([{1}, {2}], {0: 501, 1: 502}, {}),  # anchored to two persons
        ([{1}, {2}], {0: 501}, {1: {501}}),  # one refused the other's person
    ],
)
def test_the_three_rules_keep_two_persons_apart_at_any_cosine(photos, anchor, refused):
    sums, sizes = _persons_at(0.95)
    labels = merge_centroids(
        sums,
        sizes,
        _centroid_edges(sums, 0.5),
        0.5,
        photos=photos,
        anchor=anchor,
        refused=refused,
    )
    assert labels[0] != labels[1]


def test_a_merged_person_is_compared_by_its_new_mean():
    # c is at 0.6 to a and 0.3 to b, b at 0.9 to a: a and b merge first, and their mean is at 0.46
    # from c, under the floor, though c was at the floor to a before the merge
    a, b, c = np.eye(4)[0], np.eye(4)[1], np.eye(4)[2]
    vb = 0.9 * a + np.sqrt(0.19) * b
    y = (0.3 - 0.54) / np.sqrt(0.19)
    vc = 0.6 * a + y * b + np.sqrt(1 - 0.36 - y * y) * c
    sums = np.stack([a, vb, vc]) * 3
    labels = merge_centroids(
        sums, [3, 3, 3], _centroid_edges(sums, 0.5), 0.5, photos=[{1}, {2}, {3}]
    )
    assert labels[0] == labels[1] != labels[2]


def test_merge_centroids_checks_its_inputs():
    sums, _ = _persons_at(0.9)
    with pytest.raises(ValueError, match='one size and one photo set per row'):
        merge_centroids(sums, [1], _centroid_edges(sums, 0.5), 0.5, photos=[{1}, {2}])
    assert (
        len(merge_centroids(np.zeros((0, 4)), [], _centroid_edges(sums[:0], 0.5), 0.5, photos=[]))
        == 0
    )
