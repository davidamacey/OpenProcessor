"""The photo of each month and the marks of each day of a printed calendar (``INTERFACE.md`` section 3
facts 8 and 11).

The month photo is the best eligible photo of the source taken in that month (the memories' own
quality, favourites first, less for faces the original photo's own edge cuts: the page's crop can
not bring them back), else the best photo not used yet, so one photo is never on two months. The
holidays are the library's country's (and subdivision's) own; a library with no country shows none and
serves the sentence that says why. The birthdays of the twelve months are read by one statement; a
person a created output leaves out has none, and 29 February is kept on 28 February in a common year,
as the birthday card of the today screen reads it.

The functions open their own transactions (``eligibility`` must not run inside ``project_tx``): call
them with a session that is not inside one.
"""

from __future__ import annotations

import datetime as dt
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from src.db.repos.person_details import birthdays_in_months
from src.db.session import project_tx
from src.domain import print_words
from src.domain.birthday_rule import kept_day
from src.domain.framing import GROW_SIDE, GROW_UP
from src.domain.holidays import holidays_in
from src.services.library import settings as library_settings
from src.services.library.memory_subjects import photo_subjects
from src.services.library.people.birthdays import left_out_people
from src.services.library.prints.picks import eligible_shots, picks_of_shots


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.framing import PhotoSubject
    from src.domain.memory_selection import Shot
    from src.schemas.curation.library_prints import PrintSource
    from src.services.library.prints.picks import PrintPick

MONTHS: Final = 12
FAVOURITE_BONUS: Final = 0.01
"""As the choice's MMR: a favourite wins a tie of quality."""

EDGE_MARGIN: Final = 0.02
"""A face (grown for its hair and its sides, as the framing grows it) this near the edge of the original
photo, as a share of its size, counts as cut by it."""
PINNED_MARGIN: Final = 0.06
"""A face this near the edge of the original (measured as ``EDGE_MARGIN`` is) is not cut but pressed against
it: a crop cannot add the room, so a faces-at-the-bottom photo stays one on the page (a guess; the chapter 12
gate counts the calendar pages the judges call faces crammed at an edge)."""
PINNED_COST: Final = 0.5
"""The share of a cut face's penalty a pressed face costs."""
EDGE_PENALTY: Final = 0.2
"""Taken off the value of a photo whose faces are all cut by the original's edge; scaled by the share
of its faces that are."""

type Month = tuple[int, int]
"""``(year, month)``."""


@dataclass(frozen=True)
class DayMark:
    """A text on a day of the calendar: a holiday's name or a birthday."""

    day: dt.date
    text: str
    shorter: tuple[str, ...] = ()
    """Shorter forms of ``text``, longest first, for a day cell too narrow for it."""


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


def _grown_within(face: Sequence[float], margin: float) -> bool:
    """Whether a face grown as the framing grows it comes within ``margin`` of the photo's edge, as a share
    of its own size."""
    x0, y0, x1, y1 = face
    w, h = x1 - x0, y1 - y0
    return (
        x0 - GROW_SIDE * w < margin
        or y0 - GROW_UP * h < margin
        or x1 + GROW_SIDE * w > 1.0 - margin
        or y1 > 1.0 - margin
    )


def edge_share(subject: PhotoSubject | None) -> float:
    """How much of the faces of ``subject`` the original photo's own edge cuts, or presses against so that no
    crop can give them room (``PINNED_COST`` of a cut one). The larger of the share of the faces and the
    share of their area, so a big face run off the edge counts for more than the small faces beside it."""
    if subject is None or not subject.faces:
        return 0.0
    cost = [
        1.0
        if _grown_within(f, EDGE_MARGIN)
        else PINNED_COST
        if _grown_within(f, PINNED_MARGIN)
        else 0.0
        for f in subject.faces
    ]
    areas = [(f[2] - f[0]) * (f[3] - f[1]) for f in subject.faces]
    by_count = sum(cost) / len(cost)
    by_area = sum(c * a for c, a in zip(cost, areas, strict=True)) / sum(areas)
    return max(by_count, by_area)


def _rank(shot: Shot, subjects: Mapping[int, PhotoSubject]) -> tuple[float, dt.datetime, int]:
    value = shot.quality * shot.weight + (FAVOURITE_BONUS if shot.favourite else 0.0)
    value -= EDGE_PENALTY * edge_share(subjects.get(shot.photo_key))
    return -value, shot.taken, shot.photo_key


def best_per_month(
    shots: Sequence[Shot], months: Sequence[Month], subjects: Mapping[int, PhotoSubject]
) -> dict[Month, Shot]:
    """The photo of each month: the best shot taken in that calendar month (of any year of the source),
    else the best one not used yet. No shot is used twice; a month the shots run out for is left out.
    ``subjects`` are the stored faces of the shots (a shot with none is ranked by its value alone)."""
    ranked = sorted(shots, key=lambda s: _rank(s, subjects))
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
            dt.date(year, month, kept_day(year, month, row.day)),
            print_words.birthday_text(row.name),
            print_words.birthday_shorter(row.name),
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
    shots = await eligible_shots(session, project, source)
    async with project_tx(session, project):
        subjects = await photo_subjects(session, project, [s.photo_key for s in shots])
    chosen = best_per_month(shots, months, subjects)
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
