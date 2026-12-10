"""Plan 05 section 5.4 rules of the three-stack bed: order, void rules, spread, noise floor (pure, no stack)."""

from __future__ import annotations

import pytest

from scripts.research.bench3 import rules


def test_order_is_a_b_c_c_b_a_twice() -> None:
    assert rules.hold_order() == list('ABCCBA') * 2


def test_each_stack_has_four_passes() -> None:
    order = rules.hold_order()
    assert {s: order.count(s) for s in 'ABC'} == {'A': 4, 'B': 4, 'C': 4}


_US = 1_000_000  # the counters are microseconds


def _counters(**moved_us: int) -> tuple[dict[str, int], dict[str, int]]:
    before = dict.fromkeys(rules.COUNTERS, 1000)
    after = {n: 1_000 + moved_us.get(n, 0) for n in rules.COUNTERS}
    return before, after


def _fractions(wall_s: float = 20.0, **moved_us: int) -> dict[str, float]:
    return rules.counter_fractions(*_counters(**moved_us), wall_s=wall_s)


def test_load_above_eight_at_the_start_voids_the_pass() -> None:
    assert rules.void_reason(load_start=8.1, fractions=_fractions())
    assert rules.void_reason(load_start=8.0, fractions=_fractions()) is None


def test_the_load_at_the_end_is_not_judged() -> None:
    # finding 13: the end value contains the pass's own CPU work, which differs by stack
    import inspect

    assert 'load_end' not in inspect.signature(rules.void_reason).parameters


def test_counter_fractions_are_deltas_over_the_pass_wall_time() -> None:
    fractions = _fractions(wall_s=20.0, sw_power_cap=10 * _US, hw_thermal_slowdown=_US)
    assert fractions['sw_power_cap'] == pytest.approx(0.5)
    assert fractions['hw_thermal_slowdown'] == pytest.approx(0.05)
    assert fractions['sw_thermal_slowdown'] == 0.0


def test_an_idle_snapshot_that_reads_power_capped_does_not_void_a_pass_that_was_not_throttled() -> (
    None
):
    # live nvidia-smi on an idle A6000 prints "SW Power Cap : Active"; the counters did not move
    assert rules.void_reason(load_start=1, fractions=_fractions()) is None


def test_the_power_cap_is_recorded_but_never_voids() -> None:
    assert rules.void_reason(load_start=1, fractions=_fractions(sw_power_cap=19 * _US)) is None


@pytest.mark.parametrize('name', rules.VOIDING_COUNTERS)
def test_thermal_and_brake_time_above_five_percent_voids(name: str) -> None:
    reason = rules.void_reason(load_start=1, fractions=_fractions(**{name: int(1.2 * _US)}))
    assert reason is not None
    assert name in reason


def test_thermal_time_at_five_percent_or_less_passes() -> None:
    assert rules.void_reason(load_start=1, fractions=_fractions(sw_thermal_slowdown=_US)) is None


def test_a_foreign_gpu_process_voids_the_pass() -> None:
    reason = rules.void_reason(
        load_start=1, fractions=_fractions(), foreign_gpu_processes=['pid 42 python']
    )
    assert reason is not None
    assert 'foreign' in reason


def test_a_counter_that_went_backwards_is_an_error_not_a_zero() -> None:
    before = dict.fromkeys(rules.COUNTERS, 5)
    after = {**before, 'sw_power_cap': 1}
    with pytest.raises(ValueError, match='backwards'):
        rules.counter_fractions(before, after, wall_s=1.0)


def test_a_missing_counter_is_an_error() -> None:
    with pytest.raises(ValueError, match='missing'):
        rules.counter_fractions({'sw_power_cap': 1}, {'sw_power_cap': 2}, wall_s=1.0)


def test_a_zero_wall_time_is_an_error() -> None:
    with pytest.raises(ValueError, match='wall time'):
        _fractions(wall_s=0.0)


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


def test_load_is_checked_before_throttle() -> None:
    reason = rules.void_reason(load_start=9, fractions=_fractions(hw_thermal_slowdown=20 * _US))
    assert reason is not None
    assert reason.startswith('load')


def _private(**kw: str) -> bool:
    base = {
        'kind': 'photo',
        'level': 'L1',
        'stack': 'C',
        'set_name': 'coco_val2017_2000',
        'reference': '',
    }
    return rules.is_private(**{**base, **kw})


def test_a_public_row_of_a_public_set_is_publishable() -> None:
    for stack in 'ABC':
        assert _private(stack=stack) is False


def test_stack_b_video_is_private_whatever_its_label() -> None:
    assert _private(kind='video', stack='B', level='L4', set_name='video_set_v') is True
    # a B DeepStream VRAM or truth row labelled with another kind is still L4 of stack B
    assert _private(kind='vram', stack='B', level='L4', set_name='video_set_v') is True
    assert _private(kind='accuracy', stack='B', level='L4', set_name='video_set_v') is True
    assert _private(kind='video', stack='C', level='L4', set_name='video_set_v') is False


def test_a_typo_in_a_label_makes_the_row_private_not_public() -> None:
    assert _private(kind='videos', stack='B') is True
    assert _private(kind='Video', stack='B') is True
    assert _private(level='l4') is True
    assert _private(reference='deepstreem') is True


@pytest.mark.parametrize('name', ['set_p', 'nas_photos', 'op_bench_v1', '', 'coco_val2017_2001'])
def test_every_set_off_the_allowlist_is_private(name: str) -> None:
    assert _private(set_name=name) is True


def test_a_row_scored_against_deepstream_output_is_private_for_every_stack() -> None:
    for stack in 'ABC':
        assert _private(stack=stack, reference='deepstream') is True


def test_the_label_vocabularies_are_enforced_at_load() -> None:
    rules.check_row_labels('photo', 'L1', '')
    for bad in (('Video', 'L1', ''), ('photo', 'L9', ''), ('photo', 'L1', 'x')):
        with pytest.raises(ValueError, match='unknown'):
            rules.check_row_labels(*bad)


def test_unknown_stack_is_refused() -> None:
    assert rules.known_stack('C') == 'C'
    with pytest.raises(ValueError, match='unknown stack'):
        rules.known_stack('D')
