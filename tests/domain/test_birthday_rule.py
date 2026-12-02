"""The 29 February rule, once, and its three readers."""

from __future__ import annotations

import datetime as dt

import pytest

from src.domain.birthday_rule import kept_day, stored_days_kept_on
from src.domain.print_calendar import CalendarMark, mark_day


def test_a_29_february_birthday_is_kept_on_28_february_in_a_common_year_and_on_29_in_a_leap_year() -> (
    None
):
    assert kept_day(2023, 2, 29) == 28
    assert kept_day(2024, 2, 29) == 29
    assert kept_day(1900, 2, 29) == 28
    assert kept_day(2000, 2, 29) == 29
    assert kept_day(2023, 2, 28) == 28
    assert kept_day(2023, 3, 29) == 29


@pytest.mark.parametrize(
    ('day', 'stored'),
    [
        (dt.date(2023, 2, 28), [28, 29]),
        (dt.date(2024, 2, 28), [28]),
        (dt.date(2024, 2, 29), [29]),
        (dt.date(2023, 3, 1), [1]),
        (dt.date(2023, 3, 28), [28]),
    ],
)
def test_the_stored_days_a_day_shows_are_the_inverse_of_the_rule(
    day: dt.date, stored: list[int]
) -> None:
    assert stored_days_kept_on(day) == stored
    for stored_day in stored:
        assert kept_day(day.year, day.month, stored_day) == day.day


def test_the_calendar_shows_a_leap_birthday_on_28_february_but_drops_a_leap_holiday() -> None:
    birthday = CalendarMark(2, 29, 'birthday', 'x')
    holiday = CalendarMark(2, 29, 'holiday', 'x')
    assert mark_day(birthday, 2023, 2) == 28
    assert mark_day(birthday, 2024, 2) == 29
    assert mark_day(holiday, 2023, 2) is None
    assert mark_day(holiday, 2024, 2) == 29
