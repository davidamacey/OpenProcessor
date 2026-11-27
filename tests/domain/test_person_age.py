"""A person's age on a day, and the age they reach on their birthday.

Whole years from the birth date; none without a birth year or before the birth. A birthday of 29 February
falls on 28 February in a common year.
"""

from __future__ import annotations

from datetime import date

import pytest

from src.domain.fold_gallery_state import BirthDateRow
from src.domain.person_age import age_on, birthday_in, turns_on


BORN = BirthDateRow(month=3, day=14, year=2019)


@pytest.mark.parametrize(
    ('day', 'age'),
    [
        (date(2022, 3, 13), 2),
        (date(2022, 3, 14), 3),
        (date(2022, 3, 15), 3),
        (date(2019, 3, 14), 0),
        (date(2019, 3, 13), None),
        (date(2018, 12, 31), None),
    ],
)
def test_age_is_whole_years(day: date, age: int | None) -> None:
    assert age_on(BORN, day) == age


def test_no_year_has_no_age() -> None:
    assert age_on(BirthDateRow(month=3, day=14), date(2022, 3, 14)) is None
    assert turns_on(BirthDateRow(month=3, day=14), date(2022, 3, 14)) is None


def test_leap_day_born_in_common_year() -> None:
    born = BirthDateRow(month=2, day=29, year=2020)
    assert age_on(born, date(2021, 2, 27)) == 0
    assert age_on(born, date(2021, 2, 28)) == 1
    assert age_on(born, date(2024, 2, 28)) == 3
    assert age_on(born, date(2024, 2, 29)) == 4
    assert birthday_in(2023, 2, 29) == date(2023, 2, 28)
    assert birthday_in(2024, 2, 29) == date(2024, 2, 29)


def test_turns_on_only_on_the_birthday() -> None:
    assert turns_on(BORN, date(2022, 3, 14)) == 3
    assert turns_on(BORN, date(2022, 3, 13)) is None
    assert turns_on(BORN, date(2019, 3, 14)) == 0
    assert turns_on(BORN, date(2018, 3, 14)) is None


def test_turns_on_leap_day() -> None:
    born = BirthDateRow(month=2, day=29, year=2020)
    assert turns_on(born, date(2023, 2, 28)) == 3
    assert turns_on(born, date(2023, 3, 1)) is None
    assert turns_on(born, date(2024, 2, 28)) is None
    assert turns_on(born, date(2024, 2, 29)) == 4
