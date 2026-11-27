"""The catalogue rules, pure: the twin test at, under and over the limit, and the clean-up rule, which is
false for each single reason to keep and true only when none holds."""

from __future__ import annotations

import datetime as dt
from dataclasses import replace

import pytest

from src.domain.memory_catalogue import CATALOGUE_ORDER, CleanRow, earlier_kinds, is_twin, may_clean


NOW = dt.datetime(2026, 11, 27, 3, 0, tzinfo=dt.UTC)
TODAY = NOW.date()
STALE = 14

GONE = CleanRow(
    kind='on_this_day',
    state='suggested',
    has_claim=False,
    has_render=False,
    last_surfaced=TODAY - dt.timedelta(days=STALE),
    built_at=NOW - dt.timedelta(days=STALE, seconds=1),
    candidate_tonight=False,
)
"""A memory with no reason to keep it: shown exactly ``stale_days`` ago, built just over them ago."""


def test_the_order_is_calendar_birthday_holiday_trip_event() -> None:
    assert CATALOGUE_ORDER == ('calendar', 'birthday', 'holiday', 'trip', 'event')
    assert earlier_kinds('calendar') == ()
    assert earlier_kinds('trip') == ('calendar', 'birthday', 'holiday')
    assert earlier_kinds('event') == ('calendar', 'birthday', 'holiday', 'trip')
    assert earlier_kinds('period') == ()


def test_a_twin_shares_more_than_the_limit_of_the_smaller_set() -> None:
    stored = frozenset(range(10))
    at = frozenset(range(5, 15))  # 5 of 10: exactly the limit
    over = frozenset(range(4, 14))  # 6 of 10
    under = frozenset(range(6, 16))  # 4 of 10
    assert not is_twin(at, [stored], 0.5)
    assert is_twin(over, [stored], 0.5)
    assert not is_twin(under, [stored], 0.5)
    inside = frozenset(range(3))  # a small pool wholly inside a large memory
    assert is_twin(inside, [frozenset(range(100))], 0.5)
    assert is_twin(over, [frozenset({99}), stored], 0.5)
    assert not is_twin(over, [], 0.5)


def test_a_memory_with_no_reason_to_keep_it_is_cleaned() -> None:
    assert may_clean(GONE, TODAY, STALE, now=NOW)
    assert may_clean(replace(GONE, last_surfaced=None), TODAY, STALE, now=NOW)


@pytest.mark.parametrize(
    ('reason', 'kept'),
    [
        ('saved', replace(GONE, state='saved')),
        ('dismissed', replace(GONE, state='dismissed')),
        ('a claim, live or withdrawn', replace(GONE, has_claim=True)),
        ('a render', replace(GONE, has_render=True)),
        ('shown within stale_days', replace(GONE, last_surfaced=TODAY - dt.timedelta(days=13))),
        ('shown today', replace(GONE, last_surfaced=TODAY)),
        ('its candidate is here tonight', replace(GONE, candidate_tonight=True)),
        ('built within stale_days', replace(GONE, built_at=NOW - dt.timedelta(days=STALE))),
        ('never built by this generator', replace(GONE, built_at=None)),
    ],
)
def test_each_single_reason_keeps_the_memory(reason: str, kept: CleanRow) -> None:
    assert not may_clean(kept, TODAY, STALE, now=NOW), reason
