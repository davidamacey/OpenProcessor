"""Medians with distribution-free intervals and paired block ratios (Georges 2007, Kalibera and Jones 2013)."""

from __future__ import annotations

import math

import pytest

from scripts.research.bench3 import stats


def _num(row: dict[str, object], key: str) -> float:
    value = row[key]
    assert isinstance(value, float)
    return value


def test_four_passes_give_min_max_at_87_5_percent_coverage() -> None:
    ci = stats.median_interval([100.0, 103.0, 101.0, 102.0])
    assert (ci['lo'], ci['hi']) == (100.0, 103.0)
    assert ci['median'] == 101.5
    assert ci['coverage'] == pytest.approx(0.875)


def test_twelve_passes_narrow_to_the_second_order_statistics_at_95_percent() -> None:
    values = [float(v) for v in range(1, 13)]
    ci = stats.median_interval(values)
    # P(Bin(12, .5) <= 2) = 79/4096: the [x(3), x(10)] interval covers 1 - 2 * 79/4096 = 96.1 %
    assert (ci['lo'], ci['hi']) == (3.0, 10.0)
    assert ci['coverage'] == pytest.approx(1 - 2 * 79 / 4096)
    assert ci['coverage'] >= 0.95


def test_coverage_is_never_hidden_when_the_target_is_out_of_reach() -> None:
    ci = stats.median_interval([1.0, 2.0, 3.0])
    assert ci['coverage'] == pytest.approx(0.75)
    assert (ci['lo'], ci['hi']) == (1.0, 3.0)


def test_empty_series_is_an_error() -> None:
    with pytest.raises(ValueError, match='no values'):
        stats.median_interval([])


def test_the_median_is_not_moved_by_one_outlier_the_mean_would_be() -> None:
    assert stats.median_interval([100.0, 101.0, 102.0, 400.0])['median'] == 101.5


def test_block_ratio_uses_the_mean_of_each_stacks_two_symmetric_passes() -> None:
    x = {('h1', 0): [10.0, 14.0]}
    y = {('h1', 0): [5.0, 7.0]}
    assert stats.block_ratios(x, y) == [2.0]


def test_a_block_with_a_void_pass_is_dropped_from_the_pair() -> None:
    x = {('h', 0): [10.0, 10.0], ('h', 1): [10.0]}
    y = {('h', 0): [5.0, 5.0], ('h', 1): [5.0, 5.0]}
    assert stats.block_ratios(x, y) == [2.0]


def test_fewer_than_three_blocks_give_no_interval() -> None:
    x = {('h', i): [10.0, 10.0] for i in range(2)}
    y = {('h', i): [5.0, 5.0] for i in range(2)}
    out = stats.paired_ratio(x, y)
    assert out['status'] == 'insufficient'
    assert 'ratio' not in out


def test_the_bootstrap_interval_brackets_the_ratio_and_is_deterministic() -> None:
    x = {('h', i): [20.0 + i, 20.0 + i] for i in range(6)}
    y = {('h', i): [10.0, 10.0] for i in range(6)}
    a, b = stats.paired_ratio(x, y), stats.paired_ratio(x, y)
    assert a == b
    assert a['status'] == 'compared'
    assert a['blocks'] == 6
    assert _num(a, 'lo') <= _num(a, 'ratio') <= _num(a, 'hi')
    assert a['excludes_one'] is True


def test_a_ratio_whose_interval_spans_one_does_not_exclude_it() -> None:
    gaps = [0.9, 1.1, 0.95, 1.05, 1.0, 1.02]
    x = {('h', i): [10.0 * g, 10.0 * g] for i, g in enumerate(gaps)}
    y = {('h', i): [10.0, 10.0] for i in range(6)}
    assert stats.paired_ratio(x, y)['excludes_one'] is False


def test_between_restart_variation_widens_the_interval() -> None:
    same = {('h1', i): [10.0, 10.0] for i in range(6)}
    y = {('h1', i): [5.0, 5.0] for i in range(6)}
    tight = stats.paired_ratio(same, y)
    shifted = {('h1', i): [10.0, 10.0] for i in range(3)} | {
        ('h2', i): [14.0, 14.0] for i in range(3)
    }
    y2 = {k: [5.0, 5.0] for k in shifted}
    wide = stats.paired_ratio(shifted, y2)
    assert _num(wide, 'hi') - _num(wide, 'lo') > _num(tight, 'hi') - _num(tight, 'lo')


def test_bootstrap_of_one_value_is_that_value() -> None:
    ci = stats.bootstrap_median_ci([3.0, 3.0, 3.0])
    assert ci['lo'] == ci['hi'] == 3.0
    assert math.isclose(ci['median'], 3.0)


@pytest.mark.parametrize(
    ('unit', 'higher'),
    [
        ('images/s', True),
        ('photos/s', True),
        ('video hours per wall hour', True),
        ('ms', False),
        ('MiB', False),
    ],
)
def test_direction_of_a_unit(unit: str, higher: bool) -> None:
    assert stats.higher_is_better(unit) is higher
