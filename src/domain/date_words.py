"""The one rule for a date written into a served sentence: month first, "June 14, 2019".

A date that stands alone is served as ISO beside its text and formatted by the screen
(``formatDay`` of ``frontend/src/lib/format/date.ts``); a sentence that must stay served (an alt
text, a rule's reason, an event title) writes its dates through these functions so no text puts
the day before the month. Only English is shipped.
"""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    import datetime as dt

_MONTHS = (
    'January', 'February', 'March', 'April', 'May', 'June',
    'July', 'August', 'September', 'October', 'November', 'December',
)  # fmt: skip


def annual_words(month: int, day: int) -> str:
    """ "June 14": a day of a month with no year."""
    return f'{_MONTHS[month - 1]} {day}'


def day_words(day: dt.date, *, with_year: bool = True) -> str:
    """ "June 14, 2019", or "June 14" without the year; a datetime reads as its calendar day."""
    words = annual_words(day.month, day.day)
    return f'{words}, {day.year}' if with_year else words


def time_words(moment: dt.datetime) -> str:
    """ "6:22:05 PM": the clock time, twelve-hour, to the second."""
    hour = moment.hour % 12 or 12
    suffix = 'AM' if moment.hour < 12 else 'PM'
    return f'{hour}:{moment.minute:02d}:{moment.second:02d} {suffix}'


def short_month_words(month: int) -> str:
    """ "Jun": the month's three-letter name, for a mark with little room."""
    return _MONTHS[month - 1][:3]


def month_words(year: int, month: int) -> str:
    """ "June 2019"."""
    return f'{_MONTHS[month - 1]} {year}'


_WEEKDAYS = ('Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday')


def weekday_words(first_weekday: int) -> tuple[str, ...]:
    """The seven weekday names in the order of a week that starts on ``first_weekday`` (0 Monday to
    6 Sunday, as Python's ``calendar`` module numbers them): the header of a printed month."""
    start = first_weekday % 7
    return _WEEKDAYS[start:] + _WEEKDAYS[:start]


__all__ = [
    'annual_words',
    'day_words',
    'month_words',
    'short_month_words',
    'time_words',
    'weekday_words',
]
