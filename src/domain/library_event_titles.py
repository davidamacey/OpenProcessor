"""The title served for an event or a trip, composed of its own data (weekday, dates, place).

Only English is shipped (``TITLE_LANGUAGES`` of ``src/services/library/settings.py``); a language
without words is refused rather than answered in English.
"""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from datetime import datetime

WEEKDAYS = ('Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday')
MONTHS = (
    'January', 'February', 'March', 'April', 'May', 'June',
    'July', 'August', 'September', 'October', 'November', 'December',
)  # fmt: skip


def _day(moment: datetime, *, year: bool = True) -> str:
    """ "June 13, 2026": month first, as the screens write a date (``formatDay`` of the front)."""
    text = f'{MONTHS[moment.month - 1]} {moment.day}'
    return f'{text}, {moment.year}' if year else text


def event_title(
    kind: str, start: datetime, end: datetime, place_label: str | None, language: str = 'en'
) -> str:
    """The title of an event or trip of ``kind`` over ``start`` to ``end`` (local times)."""
    if language != 'en':
        msg = f'no title words for the language {language!r}'
        raise ValueError(msg)
    where = f' in {place_label}' if place_label else ''
    month = f'{MONTHS[start.month - 1]} {start.year}'
    if kind == 'trip':
        return f'Trip to {place_label}, {month}' if place_label else f'Trip, {month}'
    if start.date() == end.date():
        weekday = WEEKDAYS[start.weekday()]
        return f'{weekday}{where}' if place_label else f'{weekday}, {_day(start)}'
    return f'{_day(start, year=False)} to {_day(end, year=False)}{where}'
