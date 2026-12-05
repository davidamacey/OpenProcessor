"""The same vectors give the same partition, whatever keys the database gave their rows.

A faiss or scikit-learn k-means is a function of its row ORDER as well as the rows (random initial
centroids are picked by position), and the pool used to be ordered by item key. Two projects
holding the same photos assigned keys in a different order, so their runs differed. The pool is
now ordered by its vectors; the key only breaks a tie between identical vectors.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.services.clustering.run import canonical_pool, fit_pool


N = 600
DIM = 32


def _vectors() -> np.ndarray:
    rng = np.random.default_rng(7)
    centers = rng.normal(size=(40, DIM)).astype(np.float32)
    return centers[rng.integers(0, 40, N)] + 0.5 * rng.normal(size=(N, DIM)).astype(np.float32)


def _partition(
    method: str, keys: list[int], vectors: np.ndarray, vector_of_key: dict[int, int]
) -> frozenset[frozenset[int]]:
    """The clusters as sets of vector ids (a vector's id is stable, its key is not)."""
    sorted_keys, x = canonical_pool(keys, vectors)
    labels = fit_pool(method, x, {}, 42).labels
    groups: dict[int, set[int]] = {}
    for key, label in zip(sorted_keys, labels.tolist(), strict=True):
        groups.setdefault(label, set()).add(vector_of_key[key])
    return frozenset(frozenset(g) for g in groups.values())


@pytest.mark.parametrize('method', ['ivf', 'minibatch_kmeans'])
def test_two_runs_on_the_same_input_give_the_same_partition(method: str) -> None:
    vectors = _vectors()
    keys = list(range(N))
    by_key = {k: k for k in keys}
    assert _partition(method, keys, vectors, by_key) == _partition(method, keys, vectors, by_key)


@pytest.mark.parametrize('method', ['ivf', 'minibatch_kmeans'])
def test_other_keys_for_the_same_vectors_give_the_same_partition(method: str) -> None:
    vectors = _vectors()
    first = _partition(method, list(range(N)), vectors, {k: k for k in range(N)})
    shuffled = np.random.default_rng(11).permutation(N).tolist()  # row i holds key shuffled[i]
    second = _partition(method, shuffled, vectors, {key: row for row, key in enumerate(shuffled)})
    assert first == second


def test_identical_vectors_are_ordered_by_key() -> None:
    vectors = np.tile(np.eye(DIM, dtype=np.float32)[:1], (4, 1))
    sorted_keys, _ = canonical_pool([9, 3, 7, 1], vectors)
    assert sorted_keys == [1, 3, 7, 9]
