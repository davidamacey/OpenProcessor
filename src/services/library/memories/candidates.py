"""Candidate memories: what the library could offer, before any choice of photos (``30_p2c_create.md``
section 4.1). A producer reads events, trips, people or the library's dates and answers the candidates of
one kind whose *eligible* photos reach their minimum (the counts come from the one eligibility function,
so a candidate never counts a photo a rule removes). Producers are registered in :data:`PRODUCERS`; the
other kinds (``kinds_more.py``, ``themes.py``) are one line each at its end.

The candidate, the build context and the helpers every maker shares are in ``candidate_types.py``.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import replace
from typing import TYPE_CHECKING

from src.db.repos import (
    graph_reads,
    library_memory_person_reads as person_reads,
    library_memory_reads as reads,
)
from src.domain.event_standout import cap_per_month, event_runs
from src.domain.graph_trips import title_place
from src.services.config_store import research_kinds
from src.services.library import event_standout
from src.services.library.event_graph_facts import GraphFacts, merged
from src.services.library.meanings import document
from src.services.library.memories import (
    kinds_graph,
    kinds_more,
    periods,
    rediscover,
    themes,
    traditions,
)
from src.services.library.memories.candidate_types import (
    MAX_POOL,
    BuildContext,
    Candidate,
    Producer,
    anniversary_years,
    midnight,
    on_this_day_window,
    span_facts,
)


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

ON_THIS_DAY_DAYS = 3
RECENT_DAYS = 30
TRIP_CHUNK = 2_000
"""Trips per read of their places."""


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
        lo = midnight(centre - dt.timedelta(days=ON_THIS_DAY_DAYS))
        ranges.append((lo, lo + dt.timedelta(days=2 * ON_THIS_DAY_DAYS + 1)))
    pool = await reads.photos_in_ranges(
        session, ctx.project, ranges, ctx.eligibility.where, ctx.eligibility.params, MAX_POOL
    )
    if len(pool) < ctx.profile.minimums.on_this_day:
        return []
    years = await reads.taken_years(session, ctx.project, pool)
    if not years:
        return []
    start, end, ago = on_this_day_window(ctx.today, years, ON_THIS_DAY_DAYS)
    facts = span_facts(ctx.today, ctx.today) | {'n': ago, 'years': years}
    return [
        Candidate(
            'on_this_day',
            f'on_this_day:{ctx.today.isoformat()}',
            start,
            end,
            len(pool),
            facts,
            ranges=tuple(ranges),
            years_ago=ago,
        )
    ]


def _label_of(ctx: BuildContext, row: reads.EventRow) -> str | None:
    return row.place_label if ctx.names.event_labels else None


def _nameable(ctx: BuildContext, facts: GraphFacts) -> GraphFacts:
    """``facts`` without the name of the first-visited place where a town may not be named (the fact does not
    say whether that place is one)."""
    return facts if ctx.names.towns else replace(facts, first_name=None)


async def _from_entities(
    session: AsyncSession,
    ctx: BuildContext,
    kind: str,
    groups: list[list[reads.EventRow]],
    minimum: int,
    places: Mapping[int, str | None] | None = None,
    graph: Mapping[int, GraphFacts] | None = None,
    away: Mapping[int, frozenset[dt.date]] | None = None,
) -> list[Candidate]:
    """One candidate per group of events or trips (a group of one is the usual case; consecutive days of a
    stay are one group, named by its first event), when its eligible photos reach ``minimum``. The place of a
    group is its first row's ``place_label`` (only while the location policy lets it be said), or
    ``places[entity key]`` when ``places`` is given. With ``away``
    (a trip's days away from home by entity key) a group with no such day is no candidate, and the period of
    the rest is the span of those days."""
    counts = await reads.eligible_counts(
        session,
        ctx.project,
        [r.entity_key for g in groups for r in g],
        ctx.eligibility.where,
        ctx.eligibility.params,
    )
    out = []
    for g in groups:
        first = g[0]
        n = sum(counts.get(r.entity_key, 0) for r in g)
        if n < minimum:
            continue
        start, end = min(r.start_local for r in g).date(), max(r.end_local for r in g).date()
        days = None if away is None else away.get(first.entity_key, frozenset())
        if days is not None:
            if not days:
                continue
            start, end = min(days), max(days)
        recent = 0 <= (ctx.today - end).days <= RECENT_DAYS
        out.append(
            Candidate(
                kind,
                f'{kind}:{first.entity_key}',
                start,
                end,
                n,
                span_facts(
                    start,
                    end,
                    _label_of(ctx, first) if places is None else places.get(first.entity_key),
                )
                | ({} if days is None else {'days': len(days)}),
                entity_key=first.entity_key,
                joined=tuple(r.entity_key for r in g[1:]),
                away_days=days,
                away_from_home=any(r.away_from_home for r in g),
                occasion=1.0 if recent else 0.0,
                years_ago=anniversary_years(end, ctx.today),
                graph=None
                if graph is None
                else _nameable(ctx, merged(graph.get(r.entity_key, GraphFacts()) for r in g)),
            )
        )
    return out


async def _trip_places(
    session: AsyncSession, ctx: BuildContext, rows: list[reads.EventRow]
) -> dict[int, str | None]:
    """The title place of each trip that has one: the place or two places holding more than half of its events
    (:func:`~src.domain.graph_trips.title_place`), read from the graph's ``at`` relations. A trip with no such
    place (none known, or none holds enough) has no entry, so its title carries the dates alone."""
    keys = [r.entity_key for r in rows]
    found: dict[int, str | None] = {}
    for start in range(0, len(keys), TRIP_CHUNK):
        chunk = keys[start : start + TRIP_CHUNK]
        for key, places in (await graph_reads.trip_places(session, ctx.project, chunk)).items():
            found[key] = title_place([p for p in places if ctx.names.names(p.key)])
    return found


async def trips(session: AsyncSession, ctx: BuildContext) -> list[Candidate]:
    """Every trip with enough eligible photos; one near an anniversary or its end scores higher."""
    rows = await event_standout.event_rows(session, ctx.project, 'trip')
    return await _from_entities(
        session,
        ctx,
        'trip',
        [[r] for r in rows],
        ctx.profile.minimums.trip,
        await _trip_places(session, ctx, rows),
        away=_away_days(await event_standout.event_rows(session, ctx.project, 'event')),
    )


def _away_days(events: Sequence[reads.EventRow]) -> dict[int, frozenset[dt.date]]:
    """The local days of each trip (by entity key) on which one of its events is away from home: the days with
    evidence of being away. A trip holds the photos of those days and no other (a day at home between two
    outings is not part of it)."""
    days: dict[int, set[dt.date]] = {}
    for e in events:
        if e.parent_trip_key is not None and e.away_from_home:
            span = (e.end_local.date() - e.start_local.date()).days
            days.setdefault(e.parent_trip_key, set()).update(
                e.start_local.date() + dt.timedelta(days=i) for i in range(span + 1)
            )
    return {key: frozenset(found) for key, found in days.items()}


async def _event_runs(
    session: AsyncSession, ctx: BuildContext
) -> tuple[dict[int, reads.EventRow], list[tuple[int, ...]], dict[int, GraphFacts]]:
    """Every event and trip of the library by key, and the runs of events that stand out
    (:mod:`src.domain.event_standout`: an ordinary day is no memory, consecutive days of a stay are one) with
    at least ``event_photos`` photos and ``event_median_factor`` times the median event, at most
    ``max_events_per_month`` of each month."""
    m = ctx.profile.minimums
    median = await reads.median_event_size(session, ctx.project)
    judged = await event_standout.standouts_of(
        session, ctx.project, ctx.profile, ctx.eligibility.excluded_persons
    )
    by_key = {r.entity_key: r for r in judged.rows}
    big = max(m.event_photos, m.event_median_factor * median)
    runs = [
        run
        for run in event_runs(judged.facts, judged.found, ctx.profile.standout)
        if sum(by_key[k].photo_count for k in run) >= big
    ]
    capped = cap_per_month(
        runs,
        {k: r.start_local for k, r in by_key.items()},
        {k: s.score for k, s in judged.found.items()},
        ctx.profile.surfacing.max_events_per_month,
    )
    return by_key, capped, judged.graph


async def events(session: AsyncSession, ctx: BuildContext) -> list[Candidate]:
    """The event memories: the runs of :func:`_event_runs`, one candidate each."""
    by_key, runs, graph = await _event_runs(session, ctx)
    return await _from_entities(
        session,
        ctx,
        'event',
        [[by_key[k] for k in run] for run in runs],
        ctx.profile.minimums.event,
        graph=graph,
    )


async def people(session: AsyncSession, ctx: BuildContext) -> list[Candidate]:
    """For each named, important person: their eligible photos through the years, when they span enough
    events."""
    m = ctx.profile.minimums
    out = []
    for person in await person_reads.important_people(
        session, ctx.project, m.person_photos, ctx.profile.graph.person_min_days
    ):
        if person.name is None:
            continue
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
    by_key, runs, _graph = await _event_runs(session, ctx) if found else ({}, [], {})
    return [
        Candidate(
            'period',
            f'period:{x.unit}:{x.start.isoformat()}',
            x.start,
            x.end,
            x.n,
            {'month': x.start.month, 'year': x.start.year, 'unit': x.unit},
            ranges=((midnight(x.start), midnight(x.end + dt.timedelta(days=1))),),
            featured_entities=_standout_entities(x, by_key, runs),
        )
        for x in found
    ]


def _standout_entities(
    period: periods.Period, by_key: dict[int, reads.EventRow], runs: list[tuple[int, ...]]
) -> tuple[int, ...] | None:
    """The events of the standout runs that start in a month, so the month memory is chosen from them and the
    best of the rest (empty for a month with none); ``None`` for a year, which is chosen from all its photos."""
    if period.unit != 'month':
        return None
    month = (period.start.year, period.start.month)
    return tuple(
        k
        for run in runs
        if (by_key[run[0]].start_local.year, by_key[run[0]].start_local.month) == month
        for k in run
    )


async def meanings_readable() -> bool:
    """Whether the theme slice can know tonight's themes: ``False`` while the library holds a meanings
    document that no longer fits its model (``document.load_set`` then answers ``None`` as if there were
    none, and the slice would see no candidate)."""
    if await document.load_set() is not None:
        return True
    return await research_kinds.get_document(document.KIND, document.DOCUMENT) is None


INPUTS_READABLE: dict[str, Callable[[], Awaitable[bool]]] = {'theme': meanings_readable}
"""Per kind, whether the inputs its producer reads can be read now. A slice whose inputs cannot is not
built and does not count as finished, so the clean-up does not take its memories for absent candidates."""


PRODUCERS: tuple[tuple[str, Producer], ...] = (
    ('calendar', kinds_more.calendar_entries),
    ('birthday', kinds_more.birthdays),
    ('holiday', kinds_more.holidays),
    ('trip', trips),
    ('event', events),
    ('on_this_day', on_this_day),
    ('person', people),
    ('group', kinds_graph.groups),
    ('last_seen', kinds_graph.last_seen),
    ('theme', themes.theme_candidates),
    ('rediscover', rediscover.rediscover),
    ('tradition', traditions.traditions),
    ('period', period_candidates),
)
"""``(memory kind, producer)``; a build slices by kind, so a killed build resumes at the next kind. The kinds
of :data:`~src.domain.memory_catalogue.CATALOGUE_ORDER` come first and in that order, so a twin's winner is
stored before the later kind's slice reads it."""
