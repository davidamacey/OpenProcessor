"""Candidate makers of the two kinds the knowledge graph adds (``knowledge_graph_plan.md`` section 8.2):

* **group** ("over the years" for a social group): a group that gathered on at least ``minimums.group_days`` days
  spanning at least ``minimums.group_span_days``, none of its members excluded; its pool is the eligible photos of its
  gatherings that show at least two of its members, at least ``minimums.group`` of them.
* **last_seen** ("the last time with ..."): a named, important, not excluded person whose latest event ended at least a
  year ago, offered within a week of that event's anniversary; its pool is that event's eligible photos with the
  person, at least ``minimums.last_seen`` of them.

Neither has a daily slot of its own: they compete in the existing pick. The pool is read here (as the rediscovered
photos are), so a candidate never counts a photo a rule removes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.db.repos import graph_trigger_reads as graph, library_memory_person_reads as person_reads
from src.domain.graph_triggers import (
    LAST_SEEN_LONG_AGO_DAYS,
    LAST_SEEN_WINDOW_DAYS,
    near_anniversary,
)
from src.services.library.memories.candidate_types import (
    MAX_POOL,
    BuildContext,
    Candidate,
    anniversary_years,
    span_facts,
)


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession


async def groups(session: AsyncSession, ctx: BuildContext) -> list[Candidate]:
    """One candidate per group with enough gathering days over a long enough span and enough photos of two members."""
    m = ctx.profile.minimums
    out: list[Candidate] = []
    found = await graph.group_candidates(
        session,
        ctx.project,
        ctx.eligibility.excluded_persons,
        min_days=m.group_days,
        min_span_days=m.group_span_days,
    )
    for g in found:
        if g.first_at is None or g.last_at is None:
            continue
        pool = await person_reads.group_photos(
            session,
            ctx.project,
            g.group_key,
            g.members,
            ctx.eligibility.where,
            ctx.eligibility.params,
            MAX_POOL,
        )
        if len(pool) < m.group:
            continue
        out.append(
            Candidate(
                'group',
                f'group:{g.group_key}',
                g.first_at,
                g.last_at,
                len(pool),
                span_facts(g.first_at, g.last_at),
                photo_keys=tuple(pool),
                group_key=g.group_key,
                members=g.members,
            )
        )
    return out


async def last_seen(session: AsyncSession, ctx: BuildContext) -> list[Candidate]:
    """One candidate per named important person whose last event is a year or more back and whose anniversary is
    this week."""
    m = ctx.profile.minimums
    named = {
        p.person_key: p.name
        for p in await person_reads.important_people(
            session, ctx.project, m.person_photos, ctx.profile.graph.person_min_days
        )
        if p.name is not None
    }
    out: list[Candidate] = []
    seen = await graph.last_seen_candidates(
        session,
        ctx.project,
        sorted(named),
        ctx.eligibility.excluded_persons,
        ctx.today,
        LAST_SEEN_LONG_AGO_DAYS,
    )
    for person, event, first_at, last_at in seen:
        if not near_anniversary(last_at.date(), ctx.today, LAST_SEEN_WINDOW_DAYS):
            continue
        pool = await person_reads.person_photos_at(
            session,
            ctx.project,
            person,
            event,
            ctx.eligibility.where,
            ctx.eligibility.params,
            MAX_POOL,
        )
        if len(pool) < m.last_seen:
            continue
        start, end = first_at.date(), last_at.date()
        out.append(
            Candidate(
                'last_seen',
                f'last_seen:{person}:{event}',
                start,
                end,
                len(pool),
                span_facts(start, end) | {'person': named[person]},
                photo_keys=tuple(pool),
                person_key=person,
                about_event=event,
                years_ago=anniversary_years(end, ctx.today),
            )
        )
    return out
