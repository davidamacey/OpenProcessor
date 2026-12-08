"""The fit of the body link's cut: the pair lists and the lowest cosine that keeps different persons out."""

from __future__ import annotations

import numpy as np

from scripts.bench import library_fit_body_cut as fit


def _unit(rows: list[list[float]]) -> np.ndarray:
    m = np.array(rows, np.float32)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def test_pairs_are_split_by_person_and_each_pair_counts_once() -> None:
    vectors = _unit([[1, 0], [1, 0.1], [0, 1]])
    same, different = fit.pair_cosines(vectors, [7, 7, 8])
    assert len(same) == 1
    assert same[0] > 0.99
    assert len(different) == 2
    assert all(c < 0.2 for c in different)


def test_the_cut_is_the_lowest_cosine_that_keeps_different_persons_within_the_bound() -> None:
    rng = np.random.default_rng(1)
    different = rng.uniform(0.0, 0.60, size=20_000).astype(np.float32)
    same = rng.uniform(0.55, 1.0, size=500).astype(np.float32)
    result, code = fit.fit_cut(same, different)
    assert code == 0
    assert result['verdict'] == 'fitted'
    # 0.59 lets 1 in 60 different pairs through (under 0.02); 0.58 would let 1 in 30
    assert result['cut'] == 0.59
    assert 0.01 < result['different_pairs_at_cut']['rate'] <= fit.PAIR_FALSE_MAX


def test_no_cut_fits_when_different_persons_look_alike_everywhere() -> None:
    different = np.full(5_000, 0.99, np.float32)
    result, code = fit.fit_cut(np.full(500, 0.99, np.float32), different)
    assert code == fit.EXIT_NO_FIT
    assert 'cut' not in result


def test_too_few_pairs_stop_the_fit() -> None:
    result, code = fit.fit_cut(np.ones(10, np.float32), np.zeros(10, np.float32))
    assert code == fit.EXIT_TOO_FEW
    assert 'too few pairs' in result['verdict']
