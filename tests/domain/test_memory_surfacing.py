"""The daily pick's rules, pure: the reason a memory is shown today, the terms of its score for the day, and
the year-in-review window on both sides of the new year."""

from __future__ import annotations

import datetime as dt
from dataclasses import replace
from typing import Any

import pytest

from src.domain.memory_scoring import GAINS, Weights, weighed
from src.domain.memory_surfacing import (
    MemoryFacts,
    Reason,
    SurfaceRules,
    day_terms,
    in_year_review_window,
    reason_today,
    review_year,
)


TODAY = dt.date(2026, 11, 27)
RULES = SurfaceRules(
    anniversary_years=(1, 2, 5, 10),
    shown_days=30,
    year_in_review_from='12-20',
    year_in_review_to='01-06',
)
TERMS = {
    'size': 2.0,
    'people': 1.0,
    'novelty': 0.0,
    'occasion': 1.0,
    'quality': 0.5,
    'anniversary': 0.0,
    'recently_shown': 0.4,
    'show_less': 0.0,
}


def facts(kind: str = 'trip', **fields: Any) -> MemoryFacts:
    base = MemoryFacts(
        entity_key=1,
        kind=kind,
        period_start=dt.date(2021, 6, 10),
        period_end=dt.date(2021, 6, 14),
        stage='ready',
        state='suggested',
        terms=TERMS,
        last_surfaced=None,
        years_ago=None,
    )
    return replace(base, **fields)


def test_a_memory_never_surfaced_is_new() -> None:
    assert reason_today(facts(), TODAY, RULES) == Reason('new', None)


def test_a_memory_surfaced_before_with_no_date_to_come_back_on_has_no_reason() -> None:
    assert reason_today(facts(last_surfaced=dt.date(2026, 1, 3)), TODAY, RULES) is None


@pytest.mark.parametrize('years', [1, 2, 5, 10])
def test_a_memory_comes_back_on_each_year_of_the_profile(years: int) -> None:
    got = reason_today(facts(last_surfaced=dt.date(2026, 1, 3), years_ago=years), TODAY, RULES)
    assert got == Reason('anniversary', years)


def test_a_year_not_in_the_profile_is_not_an_anniversary() -> None:
    assert reason_today(facts(last_surfaced=dt.date(2026, 1, 3), years_ago=3), TODAY, RULES) is None
    assert reason_today(facts(years_ago=3), TODAY, RULES) == Reason('new', None)


def test_an_anniversary_beats_new() -> None:
    assert reason_today(facts(years_ago=5), TODAY, RULES) == Reason('anniversary', 5)


def test_the_profile_decides_which_years() -> None:
    rules = replace(RULES, anniversary_years=(3,))
    assert reason_today(facts(years_ago=3), TODAY, rules) == Reason('anniversary', 3)
    assert reason_today(facts(last_surfaced=dt.date(2026, 1, 3), years_ago=1), TODAY, rules) is None


@pytest.mark.parametrize('kind', ['trip', 'event', 'calendar', 'birthday', 'holiday', 'period'])
def test_a_draft_and_a_dismissed_memory_have_no_reason(kind: str) -> None:
    assert reason_today(facts(kind, stage='draft'), TODAY, RULES) is None
    assert reason_today(facts(kind, state='dismissed'), TODAY, RULES) is None
    assert reason_today(facts(kind, state='dismissed', years_ago=5), TODAY, RULES) is None


@pytest.mark.parametrize(
    ('day', 'near'),
    [
        (dt.date(2025, 11, 26), True),
        (dt.date(2025, 11, 27), True),
        (dt.date(2025, 11, 28), True),
        (dt.date(2025, 11, 25), False),
        (dt.date(2025, 11, 29), False),
    ],
)
@pytest.mark.parametrize('kind', ['birthday', 'holiday'])
def test_a_birthday_and_a_holiday_are_an_occasion_within_a_day_of_their_date(
    kind: str, day: dt.date, near: bool
) -> None:
    row = facts(
        kind,
        period_start=day - dt.timedelta(days=1),
        period_end=day + dt.timedelta(days=1),
        last_surfaced=dt.date(2026, 1, 3),
    )
    assert reason_today(row, TODAY, RULES) == (Reason('occasion', 1) if near else None)


def test_the_occasion_of_a_birthday_counts_the_years_back() -> None:
    row = facts(
        'birthday',
        period_start=dt.date(2021, 11, 26),
        period_end=dt.date(2021, 11, 28),
        years_ago=5,
    )
    assert reason_today(row, TODAY, RULES) == Reason('occasion', 5)


def test_a_birthday_of_this_year_is_not_an_earlier_year() -> None:
    row = facts('birthday', period_start=dt.date(2026, 11, 25), period_end=dt.date(2026, 11, 27))
    assert reason_today(row, TODAY, RULES) == Reason('new', None)


def test_an_occasion_across_the_new_year() -> None:
    row = facts(
        'birthday',
        period_start=dt.date(2025, 12, 30),
        period_end=dt.date(2026, 1, 1),
        last_surfaced=dt.date(2026, 1, 3),
    )
    assert reason_today(row, dt.date(2027, 1, 1), RULES) == Reason('occasion', 1)


def test_the_leap_day_birthday_is_kept_on_the_28th_of_a_common_year() -> None:
    row = facts(
        'birthday',
        period_start=dt.date(2024, 2, 28),
        period_end=dt.date(2024, 3, 1),
        last_surfaced=dt.date(2025, 1, 3),
    )
    assert reason_today(row, dt.date(2027, 2, 28), RULES) == Reason('occasion', 3)


def test_on_this_day_is_an_occasion_only_on_its_own_day() -> None:
    mid = dt.date(2026, 11, 27)
    row = facts(
        'on_this_day',
        period_start=mid - dt.timedelta(days=3),
        period_end=mid + dt.timedelta(days=3),
    )
    assert reason_today(row, TODAY, RULES) == Reason('occasion', None)
    assert reason_today(row, mid + dt.timedelta(days=1), RULES) == Reason('new', None)


def test_a_calendar_memory_that_ended_lately_and_was_never_surfaced_is_an_occasion() -> None:
    row = facts('calendar', period_start=dt.date(2026, 11, 2), period_end=dt.date(2026, 11, 4))
    assert reason_today(row, TODAY, RULES) == Reason('occasion', None)
    edge = facts('calendar', period_start=dt.date(2026, 10, 20), period_end=dt.date(2026, 10, 28))
    assert reason_today(edge, TODAY, RULES) == Reason('occasion', None)  # 30 days ago
    out = facts('calendar', period_start=dt.date(2026, 10, 20), period_end=dt.date(2026, 10, 27))
    assert reason_today(out, TODAY, RULES) == Reason('new', None)  # 31 days ago
    seen = replace(row, last_surfaced=dt.date(2026, 11, 10))
    assert reason_today(seen, TODAY, RULES) is None


def test_the_year_in_review_of_last_year_inside_the_window() -> None:
    row = facts('period', period_start=dt.date(2026, 1, 1), period_end=dt.date(2026, 12, 31))
    assert reason_today(row, dt.date(2027, 1, 3), RULES) == Reason('year_in_review', None)
    assert reason_today(row, dt.date(2026, 12, 28), RULES) == Reason('year_in_review', None)


def test_the_year_in_review_is_offered_again_a_year_later() -> None:
    row = facts(
        'period',
        period_start=dt.date(2026, 1, 1),
        period_end=dt.date(2026, 12, 31),
        last_surfaced=dt.date(2026, 12, 21),
    )
    assert reason_today(row, dt.date(2027, 1, 3), RULES) == Reason('year_in_review', None)


def test_a_month_or_another_year_is_not_the_year_in_review() -> None:
    month = facts('period', period_start=dt.date(2026, 5, 1), period_end=dt.date(2026, 5, 31))
    assert reason_today(month, dt.date(2027, 1, 3), RULES) == Reason('new', None)
    older = facts('period', period_start=dt.date(2025, 1, 1), period_end=dt.date(2025, 12, 31))
    assert reason_today(older, dt.date(2027, 1, 3), RULES) == Reason('new', None)
    outside = facts('period', period_start=dt.date(2026, 1, 1), period_end=dt.date(2026, 12, 31))
    assert reason_today(outside, dt.date(2027, 1, 7), RULES) == Reason('new', None)


@pytest.mark.parametrize('kind', ['rediscover', 'tradition'])
def test_rediscover_and_tradition_are_their_own_reason_when_never_surfaced(kind: str) -> None:
    assert reason_today(facts(kind), TODAY, RULES) == Reason(kind, None)


@pytest.mark.parametrize('kind', ['rediscover', 'tradition'])
def test_rediscover_and_tradition_come_back_near_their_date(kind: str) -> None:
    seen = facts(kind, last_surfaced=dt.date(2025, 11, 20))
    assert reason_today(seen, TODAY, RULES) is None
    near = replace(seen, years_ago=3)
    assert reason_today(near, TODAY, RULES) == Reason(kind, 3)


@pytest.mark.parametrize(
    ('day', 'inside'),
    [
        (dt.date(2026, 12, 19), False),
        (dt.date(2026, 12, 20), True),
        (dt.date(2026, 12, 31), True),
        (dt.date(2027, 1, 1), True),
        (dt.date(2027, 1, 6), True),
        (dt.date(2027, 1, 7), False),
        (dt.date(2026, 6, 15), False),
    ],
)
def test_the_window_crosses_the_new_year(day: dt.date, inside: bool) -> None:
    assert in_year_review_window(day, '12-20', '01-06') is inside


def test_a_window_inside_one_year() -> None:
    assert in_year_review_window(dt.date(2026, 3, 5), '03-01', '03-10')
    assert not in_year_review_window(dt.date(2026, 3, 11), '03-01', '03-10')
    assert not in_year_review_window(dt.date(2026, 2, 28), '03-01', '03-10')


def test_the_year_reviewed_is_the_one_that_just_ended_or_is_ending() -> None:
    assert review_year(dt.date(2026, 12, 28), '12-20', '01-06') == 2026
    assert review_year(dt.date(2027, 1, 3), '12-20', '01-06') == 2026
    assert review_year(dt.date(2026, 3, 5), '03-01', '03-10') == 2025


def test_the_terms_of_the_day_recompute_the_three_that_depend_on_it() -> None:
    row = facts(years_ago=5, last_surfaced=None)
    got = day_terms(row, TODAY, 2, RULES)
    assert got['anniversary'] == 1.0
    assert got['occasion'] == 0.0
    assert got['recently_shown'] == 1.0  # two dismissed of the kind, never seen: 0 + 0.5 * 2
    assert got['size'] == TERMS['size']
    assert got['quality'] == TERMS['quality']
    assert set(got) == set(TERMS)


def test_the_occasion_term_is_one_only_when_the_reason_is_an_occasion() -> None:
    mid = TODAY
    row = facts(
        'on_this_day',
        period_start=mid - dt.timedelta(days=3),
        period_end=mid + dt.timedelta(days=3),
    )
    assert day_terms(row, TODAY, 0, RULES)['occasion'] == 1.0
    assert day_terms(row, TODAY + dt.timedelta(days=1), 0, RULES)['occasion'] == 0.0


def test_the_fade_runs_from_the_last_surfacing_over_shown_days() -> None:
    row = facts(last_surfaced=TODAY - dt.timedelta(days=15))
    assert day_terms(row, TODAY, 0, RULES)['recently_shown'] == pytest.approx(0.5)
    row = facts(last_surfaced=TODAY - dt.timedelta(days=30))
    assert day_terms(row, TODAY, 0, RULES)['recently_shown'] == 0.0


def test_the_stored_terms_the_build_wrote_are_not_changed() -> None:
    row = facts(years_ago=5)
    day_terms(row, TODAY, 0, RULES)
    assert TERMS['anniversary'] == 0.0
    assert TERMS['occasion'] == 1.0


def test_a_memory_with_no_stored_terms_scores_from_zeros() -> None:
    got = day_terms(facts(terms=None, years_ago=5), TODAY, 0, RULES)
    assert set(got) >= set(GAINS)
    assert got['size'] == 0.0
    assert got['anniversary'] == 1.0


def test_an_anniversary_scores_higher_than_the_same_memory_without_one() -> None:
    w = Weights(1, 1, 0.6, 1, 0.8, 0.8, 1.2)
    plain = weighed(day_terms(facts(), TODAY, 0, RULES), w)
    back = weighed(day_terms(facts(years_ago=5), TODAY, 0, RULES), w)
    assert back == pytest.approx(plain + 0.8)
