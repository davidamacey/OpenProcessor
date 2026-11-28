"""The one rule for a date written into served text: month first, as the screens write it."""

from __future__ import annotations

import datetime as dt

import pytest

from src.domain.date_words import annual_words, day_words, month_words, time_words


def test_a_day_is_month_first_with_a_comma_before_the_year() -> None:
    assert day_words(dt.date(2019, 6, 4)) == 'June 4, 2019'
    assert day_words(dt.date(2019, 6, 14), with_year=False) == 'June 14'
    assert day_words(dt.datetime.fromisoformat('2019-12-01T18:22')) == 'December 1, 2019'


def test_a_month_names_the_month_then_the_year() -> None:
    assert month_words(2019, 6) == 'June 2019'


@pytest.mark.parametrize(('month', 'day'), [(2, 29), (12, 25)])
def test_an_annual_day_has_no_year(month: int, day: int) -> None:
    assert annual_words(month, day) == f'{dt.date(2000, month, day):%B} {day}'


def test_time_words_is_twelve_hour_to_the_second() -> None:
    assert time_words(dt.datetime.fromisoformat('2019-06-14T18:22:05')) == '6:22:05 PM'
    assert time_words(dt.datetime.fromisoformat('2019-06-14T00:05:00')) == '12:05:00 AM'
