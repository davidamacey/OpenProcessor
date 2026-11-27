"""A person's age from a birth date: pure date arithmetic on local dates, never stored.

A birthday of 29 February falls on 28 February in a common year. Python ``datetime.date``
(https://docs.python.org/3/library/datetime.html#date-objects) raises ``ValueError`` for that date, which is
what :func:`birthday_in` turns into the 28th.
"""

from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from src.domain.fold_gallery_state import BirthDateRow


def birthday_in(year: int, month: int, day: int) -> date:
    """The day of the birthday ``month``-``day`` in ``year``; 29 February is 28 February in a common year."""
    try:
        return date(year, month, day)
    except ValueError:
        return date(year, month, 28)


def age_on(birth: BirthDateRow, day: date) -> int | None:
    """Whole years from the birth date to ``day``; ``None`` without a birth year or before the birth."""
    if birth.year is None:
        return None
    years = day.year - birth.year - (day < birthday_in(day.year, birth.month, birth.day))
    return years if years >= 0 else None


def turns_on(birth: BirthDateRow, day: date) -> int | None:
    """The age reached on ``day`` when it is the birthday; ``None`` on any other day or without a year."""
    if birthday_in(day.year, birth.month, birth.day) != day:
        return None
    return age_on(birth, day)
