"""The 29 February rule, once: a birthday on 29 February is kept on 28 February in a common year.

The today card, the printed calendar and the memories' annual projection all read it from here."""

from __future__ import annotations

import calendar
from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    import datetime as dt


FEBRUARY: Final = 2
LEAP_DAY: Final = 29


def kept_day(year: int, month: int, day: int) -> int:
    """The day of ``month`` a birth date on ``day`` is kept on in ``year``."""
    if (month, day) == (FEBRUARY, LEAP_DAY) and not calendar.isleap(year):
        return LEAP_DAY - 1
    return day


def stored_days_kept_on(day: dt.date) -> list[int]:
    """The stored days of ``day.month`` whose birthday is kept on ``day``: the day itself and, on 28
    February of a common year, 29 as well."""
    days = [day.day]
    if kept_day(day.year, day.month, LEAP_DAY) == day.day and day.day != LEAP_DAY:
        days.append(LEAP_DAY)
    return days
