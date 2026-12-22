"""Candidate makers of the occasion kinds: holiday, birthday and calendar (``30_p2c_create.md`` section 4.1).

* **holiday**: each public holiday of the library's country and region (its settings) with enough eligible
  photos on the day or the day either side.
* **birthday**: each year's birthday of a named person whose calendar entry a person linked to them, from
  the same three-day window.
* **calendar**: each entry a person accepted as an event, with that event's eligible photos.

Counts come through the one eligibility (the windows' counts in one statement), so a candidate never counts a
photo a rule removes. A private calendar entry's text never enters a candidate's facts.
"""

from __future__ import annotations

import asyncio
import datetime as dt
from dataclasses import replace
from typing import TYPE_CHECKING, Final

from src.core.logging import get_logger
from src.db.repos import library_memory_reads as reads, library_occasion_reads as occasions
from src.domain.calendar_words import PRIVATE_VISIBILITIES
from src.domain.fold_gallery_state import BirthDateRow
from src.domain.graph_occasions import holiday_key
from src.domain.holidays import MAX_YEARS, UnknownPlaceError, holidays_in
from src.domain.person_age import birthday_in, turns_on
from src.services.library import settings as library_settings
from src.services.library.calendar.birthdays import BIRTHDAY
from src.services.library.memories.candidate_types import (
    MAX_POOL,
    PAGE,
    BuildContext,
    Candidate,
    anniversary_years,
    midnight,
    span_facts,
)


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

logger = get_logger(__name__)

WINDOW_DAYS: Final = 1
"""A holiday's or a birthday's memory holds its day and this many days either side."""
CALENDAR_TITLE_CHARS: Final = 80


def _window(day: dt.date) -> tuple[dt.date, dt.date, tuple[dt.datetime, dt.datetime]]:
    first = day - dt.timedelta(days=WINDOW_DAYS)
    last = day + dt.timedelta(days=WINDOW_DAYS)
    return first, last, (midnight(first), midnight(last + dt.timedelta(days=1)))


async def _years(session: AsyncSession, ctx: BuildContext) -> range | None:
    """The years the library's photos span, at most :data:`~src.domain.holidays.MAX_YEARS` back from today."""
    bounds = await reads.taken_bounds(session, ctx.project)
    if bounds is None:
        return None
    first = max(bounds[0].year, ctx.today.year - (MAX_YEARS - 1))
    return range(first, min(bounds[1].year, ctx.today.year) + 1)


async def _occasion_candidates(
    session: AsyncSession,
    ctx: BuildContext,
    days: list[tuple[str, dt.date, dict[str, object]]],
    kind: str,
) -> list[Candidate]:
    """One candidate per ``(subject, day, extra facts)`` whose window holds enough eligible photos."""
    windows = [_window(day) for _subject, day, _extra in days]
    counts = await occasions.range_counts(
        session,
        ctx.project,
        [w[2] for w in windows],
        ctx.eligibility.where,
        ctx.eligibility.params,
        MAX_POOL,
    )
    out = []
    for (subject, day, extra), (first, last, window), n in zip(days, windows, counts, strict=True):
        if n < ctx.profile.minimums.on_this_day:
            continue
        out.append(
            Candidate(
                kind,
                subject,
                first,
                last,
                n,
                span_facts(day, day) | extra,
                ranges=(window,),
                occasion=1.0,
                years_ago=anniversary_years(day, ctx.today),
            )
        )
    return out


async def holidays(session: AsyncSession, ctx: BuildContext) -> list[Candidate]:
    """The holidays of the library's country (and region) that already happened and have photos. With no
    country set, or one the holiday package does not know, there are none."""
    values = await library_settings.read_values(session, ctx.project)
    years = await _years(session, ctx)
    if values.holiday_country is None or years is None:
        return []
    try:
        found = await asyncio.to_thread(
            holidays_in,
            values.holiday_country,
            values.holiday_subdivision,
            years.start,
            years.stop - 1,
        )
    except UnknownPlaceError:
        logger.info('holiday_memories_place_unknown', country=values.holiday_country)
        return []
    past = [h for h in found if h.day < ctx.today]
    days: list[tuple[str, dt.date, dict[str, object]]] = [
        (f'holiday:{h.day.year}:{h.name.casefold()}', h.day, {'event': h.name, 'holiday': h.name})
        for h in past
    ]
    keys = {
        f'holiday:{h.day.year}:{h.name.casefold()}': holiday_key(
            values.holiday_country, values.holiday_subdivision, h.name
        )
        for h in past
    }
    made = await _occasion_candidates(session, ctx, days, 'holiday')
    return [replace(c, holiday_key=keys[c.subject]) for c in made]


async def birthdays(session: AsyncSession, ctx: BuildContext) -> list[Candidate]:
    """Each year's birthday of every named person with a birth date or a linked calendar entry. A birth
    year adds the ``age`` reached to the facts and drops the years before the birth."""
    years = await _years(session, ctx)
    if years is None:
        return []
    days: list[tuple[str, dt.date, dict[str, object]]] = []
    whose: dict[str, int] = {}
    for person in await occasions.birthday_days(session, ctx.project, BIRTHDAY):
        for year in years:
            day = birthday_in(year, person.month, person.day)
            facts: dict[str, object] = {'person': person.name}
            if person.year is not None:
                age = turns_on(BirthDateRow(person.month, person.day, person.year), day)
                if age is None:
                    continue
                facts['age'] = age
            if day < ctx.today:
                subject = f'birthday:{person.person_key}:{year}'
                days.append((subject, day, facts))
                whose[subject] = person.person_key
    made = await _occasion_candidates(session, ctx, days, 'birthday')
    return [replace(c, about_persons=(whose[c.subject],)) for c in made]


def calendar_title(summary: str, visibility: str) -> str | None:
    """The entry's own title as a memory title, or ``None`` for a private entry (its text goes nowhere)
    or a blank one."""
    if visibility in PRIVATE_VISIBILITIES:
        return None
    title = ' '.join(summary.split())[:CALENDAR_TITLE_CHARS].strip()
    return title or None


async def calendar_entries(session: AsyncSession, ctx: BuildContext) -> list[Candidate]:
    """Each entry a person accepted as an event, with the event's eligible photos."""
    out: list[Candidate] = []
    after = occasions.NO_MATCH
    while True:
        page = await occasions.accepted_matches(session, ctx.project, after, PAGE)
        counts = await reads.eligible_counts(
            session,
            ctx.project,
            [m.event_entity_key for m in page],
            ctx.eligibility.where,
            ctx.eligibility.params,
        )
        for m in page:
            n = counts.get(m.event_entity_key, 0)
            if n < ctx.profile.minimums.event:
                continue
            start, end = m.start_local.date(), m.end_local.date()
            title = calendar_title(m.summary, m.visibility)
            out.append(
                Candidate(
                    'calendar',
                    f'calendar:{m.calendar_event_key}:{m.event_entity_key}',
                    start,
                    end,
                    n,
                    span_facts(start, end, m.place_label if ctx.names.event_labels else None)
                    | ({} if title is None else {'calendar_title': title}),
                    entity_key=m.event_entity_key,
                    away_from_home=m.away_from_home,
                    occasion=1.0,
                    years_ago=anniversary_years(end, ctx.today),
                )
            )
        if len(page) < PAGE:
            return out
        after = page[-1].match_id
