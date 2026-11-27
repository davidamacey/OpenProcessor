"""The library's day and hour: ``local_day``, ``local_hour``, ``local_midnight`` (the case table of the
chapter's gate)."""

from __future__ import annotations

import datetime as dt

import pytest

from src.domain.library_day import (
    UnknownZoneError,
    local_day,
    local_hour,
    local_midnight,
    zone_names,
)


def utc(y: int, mo: int, d: int, h: int = 0, mi: int = 0) -> dt.datetime:
    return dt.datetime(y, mo, d, h, mi, tzinfo=dt.UTC)


def test_new_york_evening_is_still_the_same_day_while_utc_has_turned_over() -> None:
    now = utc(2026, 11, 28, 1, 0)  # 20:00 on 27 November in New York (UTC-5)
    assert local_day(now, 'America/New_York') == dt.date(2026, 11, 27)
    assert local_day(now, None) == dt.date(2026, 11, 28)


def test_auckland_morning_is_the_next_day_while_utc_has_not_turned_over() -> None:
    now = utc(2026, 11, 26, 18, 0)  # 07:00 on 27 November in Auckland (UTC+13)
    assert local_day(now, 'Pacific/Auckland') == dt.date(2026, 11, 27)


def test_one_instant_is_two_days_at_utc_plus_13_and_utc_minus_10() -> None:
    now = utc(2026, 1, 1, 11, 0)
    assert local_day(now, 'Pacific/Tongatapu') == dt.date(2026, 1, 2)  # UTC+13
    assert local_day(now, 'Pacific/Honolulu') == dt.date(2026, 1, 1)  # UTC-10


def test_new_year_boundary_in_the_zone() -> None:
    zone = 'Europe/Lisbon'  # UTC+0 in winter
    assert local_day(utc(2026, 12, 31, 23, 30), zone) == dt.date(2026, 12, 31)
    assert local_day(utc(2027, 1, 1, 0, 30), zone) == dt.date(2027, 1, 1)
    assert local_day(utc(2026, 12, 31, 23, 30), 'Europe/Berlin') == dt.date(2027, 1, 1)


def test_the_day_holds_across_the_hour_the_clock_goes_forward() -> None:
    # America/New_York, 8 March 2026: 02:00 becomes 03:00 at 07:00 UTC
    assert local_day(utc(2026, 3, 8, 7, 0), 'America/New_York') == dt.date(2026, 3, 8)


def test_the_day_holds_across_the_hour_the_clock_goes_back() -> None:
    # America/New_York, 1 November 2026: 02:00 becomes 01:00 at 06:00 UTC
    assert local_day(utc(2026, 11, 1, 6, 30), 'America/New_York') == dt.date(2026, 11, 1)


def test_a_null_zone_is_utc() -> None:
    now = utc(2026, 6, 1, 23, 59)
    assert local_day(now, None) == dt.date(2026, 6, 1)
    assert local_day(now, 'UTC') == local_day(now, None)


def test_an_unknown_or_unsafe_name_raises() -> None:
    now = utc(2026, 6, 1)
    for name in ('Mars/Olympus', '', '../etc/passwd', 'america/new_york'):
        with pytest.raises(UnknownZoneError):
            local_day(now, name)


def test_a_naive_instant_is_refused() -> None:
    with pytest.raises(ValueError, match='timezone-aware'):
        local_day(dt.datetime.fromisoformat('2026-06-01T12:00:00'), None)


def test_the_names_are_sorted_and_hold_utc() -> None:
    names = zone_names()
    assert list(names) == sorted(names)
    assert 'UTC' in names
    assert 'Pacific/Auckland' in names


def test_auckland_morning_is_hour_7() -> None:
    assert local_hour(utc(2026, 11, 26, 18, 0), 'Pacific/Auckland') == 7


def test_one_instant_is_hour_0_at_utc_plus_13_and_hour_1_at_utc_minus_10() -> None:
    now = utc(2026, 1, 1, 11, 0)
    assert local_hour(now, 'Pacific/Tongatapu') == 0
    assert local_hour(now, 'Pacific/Honolulu') == 1


def test_the_hour_the_clock_goes_forward_has_no_local_two_oclock() -> None:
    # America/New_York, 8 March 2026: 02:00 becomes 03:00 at 07:00 UTC
    assert local_hour(utc(2026, 3, 8, 6, 59), 'America/New_York') == 1
    assert local_hour(utc(2026, 3, 8, 7, 0), 'America/New_York') == 3


def test_the_hour_the_clock_goes_back_happens_twice() -> None:
    # America/New_York, 1 November 2026: 02:00 becomes 01:00 at 06:00 UTC
    assert local_hour(utc(2026, 11, 1, 5, 30), 'America/New_York') == 1
    assert local_hour(utc(2026, 11, 1, 6, 30), 'America/New_York') == 1
    assert local_hour(utc(2026, 11, 1, 7, 30), 'America/New_York') == 2


def test_a_null_zone_is_hour_utc() -> None:
    assert local_hour(utc(2026, 6, 1, 23, 59), None) == 23


def test_the_local_midnight_is_the_instant_the_day_starts_in_the_zone() -> None:
    start = local_midnight(dt.date(2026, 6, 15), 'Pacific/Tongatapu')
    assert start == utc(2026, 6, 14, 11, 0)
    assert local_day(start, 'Pacific/Tongatapu') == dt.date(2026, 6, 15)
    assert local_midnight(dt.date(2026, 6, 15), None) == utc(2026, 6, 15, 0, 0)
