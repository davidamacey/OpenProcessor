"""The pure rules of the learned ranking: the split by time, the bounds around the defaults, the verdict and the
state a fit moves to."""

from __future__ import annotations

import datetime as dt

import pytest

from src.domain.memory_ranking import (
    FITTED,
    HIGH,
    LOW,
    MIN_DECISIONS,
    MIN_GAIN,
    MIN_PER_CLASS,
    Decision,
    bounded,
    grown,
    linear,
    split_by_time,
    state_after_fit,
    verdict,
    within_bounds,
)


DEFAULTS = {
    'size': 1.0,
    'people': 1.0,
    'novelty': 0.6,
    'occasion': 1.0,
    'quality': 0.8,
    'anniversary': 0.8,
}
T0 = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)


def _row(i: int, *, at: int | None = None, saved: bool = True) -> Decision:
    when = T0 + dt.timedelta(days=i if at is None else at)
    return Decision(i, 'trip', saved, dict.fromkeys(FITTED, 1.0), when, i)


def test_the_newest_fifth_is_held_out_and_the_rest_trains() -> None:
    rows = [_row(i) for i in range(50)]
    train, held = split_by_time(rows)
    assert [r.entity_key for r in train] == list(range(40))
    assert [r.entity_key for r in held] == list(range(40, 50))


def test_the_split_follows_the_time_of_the_decision_not_the_order_given() -> None:
    rows = [_row(0, at=30), _row(1, at=10), _row(2, at=20), _row(3, at=40), _row(4, at=50)]
    train, held = split_by_time(rows, 0.2)
    assert [r.entity_key for r in held] == [4]
    assert [r.entity_key for r in train] == [1, 2, 0, 3]


def test_the_split_is_stable_and_breaks_a_tie_by_claim_id() -> None:
    rows = [_row(i, at=5) for i in (3, 1, 2, 0)]
    first = split_by_time(rows, 0.5)
    assert first == split_by_time(list(reversed(rows)), 0.5)
    assert [r.claim_id for r in first[1]] == [2, 3]


def test_no_rows_split_into_nothing() -> None:
    assert split_by_time([]) == ([], [])


def test_the_defaults_come_back_unchanged_when_the_fit_is_the_defaults_scaled() -> None:
    assert bounded({n: 3 * w for n, w in DEFAULTS.items()}, DEFAULTS) == pytest.approx(DEFAULTS)


def test_a_fitted_weight_is_kept_at_twice_its_default() -> None:
    learned = {**dict.fromkeys(FITTED, 0.1), 'people': 50.0}
    got = bounded(learned, DEFAULTS)
    assert got['people'] == HIGH * DEFAULTS['people']
    assert within_bounds(got, DEFAULTS)


def test_a_fitted_weight_is_kept_at_half_its_default_and_a_negative_one_lands_there() -> None:
    learned = {**dict.fromkeys(FITTED, 1.0), 'novelty': -1.0, 'size': 0.0}
    got = bounded(learned, DEFAULTS)
    assert got['novelty'] == LOW * DEFAULTS['novelty']
    assert got['size'] == LOW * DEFAULTS['size']
    assert within_bounds(got, DEFAULTS)


def test_a_fit_that_sums_to_nothing_gives_the_defaults() -> None:
    learned = dict.fromkeys(FITTED, -1.0)
    assert bounded(learned, DEFAULTS) == DEFAULTS


def test_recently_shown_is_never_part_of_the_fit() -> None:
    assert 'recently_shown' not in FITTED
    assert 'show_less' not in FITTED


def test_within_bounds_refuses_a_weight_past_either_bound() -> None:
    assert not within_bounds({**DEFAULTS, 'people': 2.1}, DEFAULTS)
    assert not within_bounds({**DEFAULTS, 'size': 0.4}, DEFAULTS)
    assert within_bounds(DEFAULTS, DEFAULTS)


def test_linear_is_the_weighted_sum_of_the_fitted_terms_only() -> None:
    terms = {**dict.fromkeys(FITTED, 1.0), 'recently_shown': 9.0, 'show_less': 9.0}
    assert linear(terms, DEFAULTS) == pytest.approx(sum(DEFAULTS.values()))


def _verdict(**changes: object) -> str:
    base: dict = {
        'n': 80,
        'n_heldout': 16,
        'auc_default': 0.6,
        'auc_learned': 0.8,
        'train_saved': 30,
        'train_dismissed': 34,
    }
    return verdict(**{**base, **changes})


def test_a_clear_gain_on_enough_choices_is_offered() -> None:
    assert _verdict() == 'offered'


def test_under_fifty_choices_is_not_enough() -> None:
    assert _verdict(n=MIN_DECISIONS - 1) == 'not_enough'
    assert _verdict(n=MIN_DECISIONS) == 'offered'


def test_under_ten_of_a_class_in_the_training_part_is_not_enough() -> None:
    assert _verdict(train_saved=MIN_PER_CLASS - 1) == 'not_enough'
    assert _verdict(train_dismissed=MIN_PER_CLASS - 1) == 'not_enough'
    assert _verdict(train_saved=MIN_PER_CLASS, train_dismissed=MIN_PER_CLASS) == 'offered'


def test_a_held_out_part_of_one_class_or_under_ten_rows_is_not_enough() -> None:
    assert _verdict(auc_default=None, auc_learned=None) == 'not_enough'
    assert _verdict(n_heldout=MIN_PER_CLASS - 1) == 'not_enough'


def test_a_gain_under_the_line_is_no_gain_and_the_line_itself_is_offered() -> None:
    assert _verdict(auc_default=0.6, auc_learned=0.6 + MIN_GAIN - 0.005) == 'no_gain'
    assert _verdict(auc_default=0.6, auc_learned=0.6 + MIN_GAIN) == 'offered'
    assert _verdict(auc_default=0.7, auc_learned=0.6) == 'no_gain'


def test_a_fit_never_turns_the_ranking_on_but_keeps_it_on_while_it_gains() -> None:
    assert state_after_fit('off', 'offered') == 'offered'
    assert state_after_fit('offered', 'offered') == 'offered'
    assert state_after_fit('not_enough', 'offered') == 'offered'
    assert state_after_fit('on', 'offered') == 'on'


def test_a_fit_without_a_gain_ends_the_ranking_and_says_why() -> None:
    assert state_after_fit('on', 'no_gain') == 'no_gain'
    assert state_after_fit('on', 'not_enough') == 'not_enough'
    assert state_after_fit('offered', 'no_gain') == 'no_gain'


def test_the_fit_starts_again_after_ten_more_choices() -> None:
    assert grown(60, 50)
    assert not grown(59, 50)
    assert grown(10, 0)
    assert not grown(5_010, 5_000)
    assert not grown(9_999, 5_000)
