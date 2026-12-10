"""Plan 05 section 5.4 rules of the three-stack bed: order, void rules, spread, noise floor (pure, no stack)."""

from __future__ import annotations

import pytest

from scripts.research.bench3 import rules


def test_order_is_a_b_c_c_b_a_twice() -> None:
    assert rules.hold_order() == list('ABCCBA') * 2


def test_each_stack_has_four_passes() -> None:
    order = rules.hold_order()
    assert {s: order.count(s) for s in 'ABC'} == {'A': 4, 'B': 4, 'C': 4}


def test_load_above_eight_voids_the_row_at_either_end() -> None:
    assert rules.void_reason(load_start=8.1, load_end=1.0, clocks_before='', clocks_after='')
    assert rules.void_reason(load_start=1.0, load_end=9.0, clocks_before='', clocks_after='')
    assert (
        rules.void_reason(load_start=8.0, load_end=8.0, clocks_before='', clocks_after='') is None
    )


_ACTIVE = """    Clocks Event Reasons
        Idle                              : Not Active
        SW Power Cap                      : Active
        HW Slowdown                       : Not Active
"""
_QUIET = """    Clocks Event Reasons
        Idle                              : Active
        Applications Clocks Setting       : Not Active
        SW Power Cap                      : Not Active
        HW Thermal Slowdown               : Not Active
"""


def test_active_power_or_thermal_reason_voids_but_idle_does_not() -> None:
    assert 'SW Power Cap' in (
        rules.void_reason(load_start=1, load_end=1, clocks_before=_QUIET, clocks_after=_ACTIVE)
        or ''
    )
    assert (
        rules.void_reason(load_start=1, load_end=1, clocks_before=_QUIET, clocks_after=_QUIET)
        is None
    )


def test_throttle_reasons_parse_every_slowdown_family() -> None:
    text = 'HW Thermal Slowdown : Active\nSW Thermal Slowdown : Active\nHW Power Brake Slowdown : Active\nHW Slowdown : Not Active'
    assert rules.active_throttle_reasons(text) == [
        'HW Thermal Slowdown',
        'SW Thermal Slowdown',
        'HW Power Brake Slowdown',
    ]


def test_spread_is_range_over_mean() -> None:
    assert rules.spread([10.0, 10.0, 10.0, 10.0]) == 0.0
    assert rules.spread([9.0, 11.0, 10.0, 10.0]) == pytest.approx(0.2)


def test_spread_needs_values() -> None:
    with pytest.raises(ValueError, match='no values'):
        rules.spread([])


def test_spread_above_ten_percent_voids_the_row() -> None:
    assert rules.spread_void([10.0, 10.0, 10.2, 10.1]) is None
    assert rules.spread_void([10.0, 12.0, 10.0, 10.0]) is not None


def test_difference_counts_only_beyond_twice_the_larger_spread() -> None:
    a = [100.0, 101.0, 99.0, 100.0]  # spread 0.02 -> absolute 2.0 when scaled by the mean
    b = [110.0, 111.0, 109.0, 110.0]
    # difference 10, larger spread 0.02 * 110 ~ 2.2, twice is 4.4: counts
    assert rules.differs(a, b) is True
    c = [101.0, 102.0, 100.0, 101.0]
    assert rules.differs(a, c) is False


def test_difference_of_identical_flat_series_is_zero() -> None:
    assert rules.differs([5.0] * 4, [5.0] * 4) is False


def test_differs_with_zero_spread_counts_any_difference() -> None:
    assert rules.differs([5.0] * 4, [5.5] * 4) is True


def test_void_row_rules_combine_in_order_load_first() -> None:
    reason = rules.void_reason(
        load_start=9, load_end=9, clocks_before=_ACTIVE, clocks_after=_ACTIVE
    )
    assert reason is not None
    assert reason.startswith('load')


def test_only_stack_b_video_is_private() -> None:
    assert rules.is_private('video', 'B') is True
    assert rules.is_private('video', 'C') is False
    assert rules.is_private('photo', 'B') is False


def test_unknown_stack_is_refused() -> None:
    assert rules.known_stack('C') == 'C'
    with pytest.raises(ValueError, match='unknown stack'):
        rules.known_stack('D')
