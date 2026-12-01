"""The photo of each month and the marks of each day of a printed calendar (``INTERFACE.md`` section 3
facts 8 and 11).

The month photo is the best eligible photo of the source taken in that month (the memories' own
quality, favourites first), else the best photo not used yet, so one photo is never on two months. The
holidays are the library's country's (and subdivision's) own; a library with no country shows none and
serves the sentence that says why. The birthdays of the twelve months are read by one statement; a
person a created output leaves out has none, and 29 February is kept on 28 February in a common year,
as the birthday card of the today screen reads it.

The functions open their own transactions (``eligibility`` must not run inside ``project_tx``): call
them with a session that is not inside one.
"""

from __future__ import annotations

import calendar
import datetime as dt
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from src.db.repos.person_details import birthdays_in_months
from src.db.session import project_tx
from src.domain import print_words
from src.domain.holidays import holidays_in
from src.services.library import settings as library_settings
from src.services.library.people.birthdays import left_out_people
from src.services.library.prints.picks import eligible_shots, picks_of_shots


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.memory_selection import Shot
    from src.schemas.curation.library_prints import PrintSource
    from src.services.library.prints.picks import PrintPick

MONTHS: Final = 12
FAVOURITE_BONUS: Final = 0.01
"""As the choice's MMR: a favourite wins a tie of quality."""
_FEBRUARY, _LEAP_DAY = 2, 29

type Month = tuple[int, int]
"""``(year, month)``."""


@dataclass(frozen=True)
class DayMark:
    """A text on a day of the calendar: a holiday's name or a birthday."""

    day: dt.date
    text: str


@dataclass(frozen=True)
class CalendarMarks:
    months: tuple[Month, ...]
    """The twelve months in print order."""
    month_photos: Mapping[Month, PrintPick]
    """The photo of each month the source could give one for; a month absent has none left."""
    holidays: tuple[DayMark, ...]
    birthdays: tuple[DayMark, ...]
    holidays_note: str | None
    """The sentence that says why no holiday is shown (the library has no holiday country); else null."""


def months_of(year: int, start_month: int) -> tuple[Month, ...]:
    """The twelve months of a calendar of ``year`` that starts at ``start_month`` (1 to 12)."""
    return tuple(
        (year + (start_month - 1 + i) // MONTHS, (start_month - 1 + i) % MONTHS + 1)
        for i in range(MONTHS)
    )


def _rank(shot: Shot) -> tuple[float, dt.datetime, int]:
    value = shot.quality * shot.weight + (FAVOURITE_BONUS if shot.favourite else 0.0)
    return -value, shot.taken, shot.photo_key


def best_per_month(shots: Sequence[Shot], months: Sequence[Month]) -> dict[Month, Shot]:
    """The photo of each month: the best shot taken in that calendar month (of any year of the source),
    else the best one not used yet. No shot is used twice; a month the shots run out for is left out."""
    ranked = sorted(shots, key=_rank)
    by_month: defaultdict[int, list[Shot]] = defaultdict(list)
    for s in ranked:
        by_month[s.taken.month].append(s)
    chosen: dict[Month, Shot] = {}
    used: set[int] = set()
    for ym in months:
        if by_month[ym[1]]:
            chosen[ym] = by_month[ym[1]][0]
            used.add(chosen[ym].photo_key)
    spare = (s for s in ranked if s.photo_key not in used)
    for ym in months:
        if ym not in chosen and (extra := next(spare, None)) is not None:
            chosen[ym] = extra
    return chosen


def _kept_on(year: int, month: int, day: int) -> int:
    """The day a birth date is kept on in ``year``: 29 February on 28 February in a common year."""
    if (month, day) == (_FEBRUARY, _LEAP_DAY) and not calendar.isleap(year):
        return day - 1
    return day


async def _holidays(
    session: AsyncSession, project: uuid.UUID, months: Sequence[Month]
) -> tuple[tuple[DayMark, ...], str | None]:
    values = await library_settings.read_values(session, project)
    if values.holiday_country is None:
        return (), print_words.NO_HOLIDAY_COUNTRY
    wanted = set(months)
    found = holidays_in(
        values.holiday_country,
        values.holiday_subdivision,
        months[0][0],
        months[-1][0],
    )
    return tuple(DayMark(h.day, h.name) for h in found if (h.day.year, h.day.month) in wanted), None


async def _birthdays(
    session: AsyncSession, project: uuid.UUID, months: Sequence[Month]
) -> tuple[DayMark, ...]:
    left_out = await left_out_people(session, project)
    rows = await birthdays_in_months(session, project, [m for _y, m in months], left_out)
    marks = [
        DayMark(
            dt.date(year, month, _kept_on(year, month, row.day)),
            print_words.birthday_text(row.name),
        )
        for year, month in months
        for row in rows
        if row.month == month
    ]
    return tuple(sorted(marks, key=lambda m: (m.day, m.text)))


async def calendar_marks(
    session: AsyncSession,
    project: uuid.UUID,
    source: PrintSource,
    *,
    year: int,
    start_month: int,
    with_holidays: bool,
    with_birthdays: bool,
) -> CalendarMarks:
    """The month photos of ``source`` and the holidays and birthdays of the twelve months of the
    calendar of ``year`` from ``start_month``."""
    months = months_of(year, start_month)
    chosen = best_per_month(await eligible_shots(session, project, source), months)
    picks = {p.photo_key: p for p in await picks_of_shots(session, project, list(chosen.values()))}
    month_photos = {ym: picks[s.photo_key] for ym, s in chosen.items() if s.photo_key in picks}
    holidays: tuple[DayMark, ...] = ()
    note: str | None = None
    birthdays: tuple[DayMark, ...] = ()
    async with project_tx(session, project):
        if with_holidays:
            holidays, note = await _holidays(session, project, months)
        if with_birthdays:
            birthdays = await _birthdays(session, project, months)
    return CalendarMarks(months, month_photos, holidays, birthdays, note)
