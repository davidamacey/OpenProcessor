"""The ``holidays`` stage: the events that celebrate a holiday of the library's place, and the events that are a present
person's birthday (``docs/design/photo_library/knowledge_graph_plan.md`` 7.7).

The holidays come from the memories' own reader (:func:`~src.domain.holidays.holidays_in`, the ``holidays`` package,
https://holidays.readthedocs.io/en/latest/); the birthdays from the memories' own birthday reader
(:func:`~src.db.repos.library_occasion_reads.birthday_days`). Events are read in key-order chunks; each chunk writes
its ``celebrates`` and ``birthday_of`` rows through the one relation writer, and checks the cancel flag first.
"""

from __future__ import annotations

import asyncio
import datetime as dt
from bisect import bisect_left, bisect_right
from typing import TYPE_CHECKING, Final, NamedTuple

from src.db.repos import graph_entities, graph_reads, graph_relations, library_memory_reads
from src.db.repos.library_occasion_reads import birthday_days
from src.db.session import async_session_factory, project_tx
from src.domain.graph_model import Relation, StageResult
from src.domain.graph_occasions import celebrates_weight, holiday_key, is_birthday
from src.domain.holidays import MAX_YEARS, holidays_in
from src.services.library import settings as library_settings
from src.services.library.calendar.birthdays import BIRTHDAY


if TYPE_CHECKING:
    from src.services.library.graph.stages import StageContext

CHUNK_EVENTS: Final = 2_000
"""Events per chunk: one transaction, one set of reads and writes."""
_ONE_DAY: Final = dt.timedelta(days=1)


class _Holiday(NamedTuple):
    day: dt.date
    key: str
    name: str


class _Span(NamedTuple):
    entity_key: int
    first: dt.date
    last: dt.date


async def _holidays(
    ctx: StageContext,
) -> tuple[list[_Holiday], dict[str, tuple[str, str, str | None]]]:
    """The holidays of the library's place in the years its photos span (the memories' window), sorted by day, and
    the ``name, country, subdivision`` of each holiday key."""
    async with async_session_factory()() as session, project_tx(session, ctx.project):
        values = await library_settings.read_values(session, ctx.project)
        bounds = await library_memory_reads.taken_bounds(session, ctx.project)
    if values.holiday_country is None or bounds is None:
        return [], {}
    first = max(bounds[0].year, ctx.today.year - (MAX_YEARS - 1))
    last = min(bounds[1].year, ctx.today.year)
    found = await asyncio.to_thread(
        holidays_in, values.holiday_country, values.holiday_subdivision, first, last
    )
    days = [
        _Holiday(
            h.day,
            holiday_key(values.holiday_country, values.holiday_subdivision, h.name),
            h.name,
        )
        for h in found
    ]
    named = {d.key: (d.name, values.holiday_country, values.holiday_subdivision) for d in days}
    return days, named


def _celebrations(
    spans: list[_Span], days: list[_Holiday], starts: list[dt.date]
) -> dict[tuple[int, str], float]:
    """The weight of each (event, holiday key) that celebrates: the holidays within a day of an event's span, the
    heaviest weight per pair."""
    out: dict[tuple[int, str], float] = {}
    for span in spans:
        lo = bisect_left(starts, span.first - _ONE_DAY)
        hi = bisect_right(starts, span.last + _ONE_DAY)
        for holiday in days[lo:hi]:
            weight = celebrates_weight(span.first, span.last, holiday.day)
            if weight:
                pair = (span.entity_key, holiday.key)
                out[pair] = max(out.get(pair, 0.0), weight)
    return out


async def run_holidays(ctx: StageContext) -> StageResult:
    """Write ``celebrates`` (event to holiday) and ``birthday_of`` (event to a present person) for every event."""
    days, named = await _holidays(ctx)
    starts = [d.day for d in days]
    async with async_session_factory()() as session, project_tx(session, ctx.project):
        birthdays = {
            d.person_key: (d.month, d.day)
            for d in await birthday_days(session, ctx.project, BIRTHDAY)
            if d.person_key not in ctx.excluded
        }
    totals = StageResult(written=0, deleted=0, unchanged=0)
    after = 0
    while not ctx.cancelled():
        async with async_session_factory()() as session, project_tx(session, ctx.project):
            events = await graph_reads.event_spans_chunk(session, ctx.project, after, CHUNK_EVENTS)
            if not events:
                break
            after = events[-1].entity_key
            spans = [_Span(e.entity_key, e.start_local.date(), e.end_local.date()) for e in events]
            keys = [s.entity_key for s in spans]
            celebrations = _celebrations(spans, days, starts)
            present = await graph_reads.present_persons(session, ctx.project, keys)
            birthday_of = {
                (s.entity_key, person): 1.0
                for s in spans
                for person in present.get(s.entity_key, ())
                if person in birthdays
                and is_birthday(
                    s.first,
                    s.last,
                    birth_month=birthdays[person][0],
                    birth_day=birthdays[person][1],
                )
            }
            holiday_keys = {key for _event, key in celebrations}
            holiday_ids = await graph_entities.ensure_holidays(
                session, ctx.project, ctx.analyser_id, {k: named[k] for k in holiday_keys}
            )
            celebrating = [
                Relation(
                    src_key=event,
                    relation='celebrates',
                    dst_key=holiday_ids[key],
                    weight=weight,
                    support=(event,),
                )
                for (event, key), weight in celebrations.items()
            ]
            birth = [
                Relation(
                    src_key=event,
                    relation='birthday_of',
                    dst_key=person,
                    weight=weight,
                    support=(event,),
                )
                for (event, person), weight in birthday_of.items()
            ]
            for relation, wanted in (('celebrates', celebrating), ('birthday_of', birth)):
                stored = await graph_relations.touched_by_events(session, relation, keys)
                result = await graph_relations.write_diff(
                    session, ctx.project, relation, ctx.analyser_id, ctx.today, wanted, stored
                )
                totals = StageResult(
                    written=totals.written + result.written,
                    deleted=totals.deleted + result.deleted,
                    unchanged=totals.unchanged + result.unchanged,
                )
    return totals
