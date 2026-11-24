from __future__ import annotations

import pytest

from scripts.bench import _eval_stats as st


def test_clopper_pearson_edges() -> None:
    assert st.clopper_pearson(0, 0) == (0.0, 1.0)
    lower, upper = st.clopper_pearson(100, 100)
    assert upper == 1.0
    assert lower == pytest.approx(0.05 ** (1 / 100))
    lower, upper = st.clopper_pearson(0, 100)
    assert lower == 0.0
    assert upper == pytest.approx(1 - 0.05 ** (1 / 100))


def test_rate_carries_counts_and_bounds() -> None:
    row = st.rate(19, 20)
    assert (row['k'], row['n'], row['rate']) == (19, 20, 0.95)
    assert row['lower95'] < 0.95 < row['upper95']
    empty = st.rate(0, 0)
    assert empty['rate'] is None
    assert (empty['lower95'], empty['upper95']) == (0.0, 1.0)


def test_wilson_known_values() -> None:
    lower, upper = st.wilson(50, 100)
    assert lower == pytest.approx(0.4038, abs=1e-3)
    assert upper == pytest.approx(0.5962, abs=1e-3)
    assert st.wilson(0, 0) == (0.0, 1.0)
    assert st.wilson(10, 10)[1] == pytest.approx(1.0)
