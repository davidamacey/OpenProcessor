"""Candidate memories: what the library could offer, before any choice of photos (``30_p2c_create.md``
section 4.1). A producer reads events, trips, people or the library's dates and answers the candidates of
one kind whose *eligible* photos reach their minimum (the counts come from the one eligibility function,
so a candidate never counts a photo a rule removes). Producers are registered in :data:`PRODUCERS`; lane
L-C3b adds its kinds there with one line each.

A candidate names where its photos are read from (an event or trip entity, date ranges, or a person) and
carries the facts a title and a score need. ``subject`` is its stable identity inside its kind (a trip's
entity key, a date range, a person), the key a rebuild finds the stored memory by.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy.ext.asyncio import AsyncSession

from src.db.repos import library_memory_person_reads as person_reads, library_memory_reads as reads
from src.services.library.memories import periods


if TYPE_CHECKING:
    from collections.abc import Mapping

    from src.schemas.curation.memories_profile import MemoriesProfileBody
    from src.services.library.memories.eligibility import Eligibility

PAGE: Final = 500
MAX_POOL: Final = 5_000
"""The most eligible photos one candidate's pool holds."""
ON_THIS_DAY_DAYS: Final = 3
ANNIVERSARY_DAYS: Final = 14
RECENT_DAYS: Final = 30


@dataclass(frozen=True)
class BuildContext:
    """What a producer reads: the bound library, its profile, today, and the eligibility as the rules
    stand now. The session is inside ``project_tx``."""

    project: Any
    profile: MemoriesProfileBody
    today: dt.date
    eligibility: Eligibility


@dataclass(frozen=True)
class Candidate:
    """One memory that could be made. ``entity_key`` (an event or trip), ``ranges`` (local date ranges) or
    ``person_key`` says where the photos are read from; ``facts`` feeds the title (``month``, ``year``,
    ``days``, ``place``, ``n``, ...)."""

    kind: str
    subject: str
    period_start: dt.date
    period_end: dt.date
    n_eligible: int
    facts: Mapping[str, Any] = field(default_factory=dict)
    entity_key: int | None = None
    ranges: tuple[tuple[dt.datetime, dt.datetime], ...] = ()
    person_key: int | None = None
    away_from_home: bool = False
    occasion: float = 0.0
    years_ago: int | None = None


Producer = Callable[[AsyncSession, BuildContext], Awaitable[list[Candidate]]]


def _midnight(day: dt.date) -> dt.datetime:
    return dt.datetime.combine(day, dt.time.min)


def _facts(start: dt.date, end: dt.date, place: str | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        'month': start.month,
        'year': start.year,
        'days': (end - start).days + 1,
    }
    if place:
        out['place'] = place
    return out


async def on_this_day(session: AsyncSession, ctx: BuildContext) -> list[Candidate]:
    """The photos of today, three days either side, in earlier years."""
    bounds = await reads.taken_bounds(session, ctx.project)
    if bounds is None or bounds[0].year >= ctx.today.year:
        return []
    ranges = []
    for year in range(bounds[0].year, ctx.today.year):
        try:
            centre = ctx.today.replace(year=year)
        except ValueError:  # 29 February in a common year
            centre = ctx.today.replace(year=year, day=28)
        lo = _midnight(centre - dt.timedelta(days=ON_THIS_DAY_DAYS))
        ranges.append((lo, lo + dt.timedelta(days=2 * ON_THIS_DAY_DAYS + 1)))
    pool = await reads.photos_in_ranges(
        session, ctx.project, ranges, ctx.eligibility.where, ctx.eligibility.params, MAX_POOL
    )
    if len(pool) < ctx.profile.minimums.on_this_day:
        return []
    newest = max(lo.year for lo, _hi in ranges)
    facts = _facts(ctx.today, ctx.today) | {'n': ctx.today.year - newest}
    start = ctx.today - dt.timedelta(days=ON_THIS_DAY_DAYS)
    end = ctx.today + dt.timedelta(days=ON_THIS_DAY_DAYS)
    return [
        Candidate(
            'on_this_day',
            f'on_this_day:{ctx.today.isoformat()}',
            start,
            end,
            len(pool),
            facts,
            ranges=tuple(ranges),
            years_ago=ctx.today.year - newest,
        )
    ]


async def _event_pages(session: AsyncSession, ctx: BuildContext, kind: str) -> list[reads.EventRow]:
    rows: list[reads.EventRow] = []
    after = None
    while True:
        page = await reads.event_rows(session, ctx.project, kind, after, PAGE)
        rows.extend(page)
        if len(page) < PAGE:
            return rows
        after = (page[-1].start_local, page[-1].entity_key)


def _anniversary(end: dt.date, today: dt.date) -> int | None:
    """The whole years since ``end`` when today is within two weeks of its anniversary."""
    years = round((today - end).days / 365.25)
    if years < 1:
        return None
    try:
        mark = end.replace(year=end.year + years)
    except ValueError:
        mark = end.replace(year=end.year + years, day=28)
    return years if abs((today - mark).days) <= ANNIVERSARY_DAYS else None


async def _from_entities(
    session: AsyncSession, ctx: BuildContext, kind: str, rows: list[reads.EventRow], minimum: int
) -> list[Candidate]:
    counts = await reads.eligible_counts(
        session,
        ctx.project,
        [r.entity_key for r in rows],
        ctx.eligibility.where,
        ctx.eligibility.params,
    )
    out = []
    for r in rows:
        n = counts.get(r.entity_key, 0)
        if n < minimum:
            continue
        start, end = r.start_local.date(), r.end_local.date()
        recent = 0 <= (ctx.today - end).days <= RECENT_DAYS
        out.append(
            Candidate(
                kind,
                f'{kind}:{r.entity_key}',
                start,
                end,
                n,
                _facts(start, end, r.place_label),
                entity_key=r.entity_key,
                away_from_home=r.away_from_home,
                occasion=1.0 if recent else 0.0,
                years_ago=_anniversary(end, ctx.today),
            )
        )
    return out


async def trips(session: AsyncSession, ctx: BuildContext) -> list[Candidate]:
    """Every trip with enough eligible photos; one near an anniversary or its end scores higher."""
    rows = await _event_pages(session, ctx, 'trip')
    return await _from_entities(session, ctx, 'trip', rows, ctx.profile.minimums.trip)


async def events(session: AsyncSession, ctx: BuildContext) -> list[Candidate]:
    """Events of at least ``event_photos`` photos and ``event_median_factor`` times the median event."""
    m = ctx.profile.minimums
    median = await reads.median_event_size(session, ctx.project)
    rows = [
        r
        for r in await _event_pages(session, ctx, 'event')
        if r.photo_count >= max(m.event_photos, m.event_median_factor * median)
    ]
    return await _from_entities(session, ctx, 'event', rows, m.event)


async def people(session: AsyncSession, ctx: BuildContext) -> list[Candidate]:
    """For each named, important person: their eligible photos through the years, when they span enough
    events."""
    m = ctx.profile.minimums
    out = []
    for person in await person_reads.important_people(session, ctx.project, m.person_photos):
        pool = await person_reads.person_photos(
            session,
            ctx.project,
            person.person_key,
            ctx.eligibility.where,
            ctx.eligibility.params,
            MAX_POOL,
        )
        if len(pool) < m.person:
            continue
        if await person_reads.events_spanned(session, ctx.project, pool) < m.person_events:
            continue
        out.append(
            Candidate(
                'person',
                f'person:{person.person_key}',
                ctx.today,
                ctx.today,
                len(pool),
                {'person': person.name, 'month': ctx.today.month, 'year': ctx.today.year},
                person_key=person.person_key,
            )
        )
    return out


async def period_candidates(session: AsyncSession, ctx: BuildContext) -> list[Candidate]:
    """Every full calendar month and year of the library with enough eligible photos, newest first (the
    cap on suggested ones is applied where the stored memories are known)."""
    bounds = await reads.taken_bounds(session, ctx.project)
    if bounds is None:
        return []
    counts = await reads.month_counts(
        session, ctx.project, ctx.eligibility.where, ctx.eligibility.params
    )
    p = ctx.profile
    found = periods.full_periods(
        counts,
        bounds[0].date(),
        ctx.today,
        min_month=p.period_min_photos_month,
        min_year=p.period_min_photos_year,
    )
    return [
        Candidate(
            'period',
            f'period:{x.unit}:{x.start.isoformat()}',
            x.start,
            x.end,
            x.n,
            {'month': x.start.month, 'year': x.start.year, 'unit': x.unit},
            ranges=((_midnight(x.start), _midnight(x.end + dt.timedelta(days=1))),),
        )
        for x in found
    ]


PRODUCERS: tuple[tuple[str, Producer], ...] = (
    ('on_this_day', on_this_day),
    ('trip', trips),
    ('event', events),
    ('person', people),
    ('period', period_candidates),
)
"""``(memory kind, producer)``; a build slices by kind, so a killed build resumes at the next kind."""
