"""Reads of the occasion memories (holiday, birthday, calendar): how many eligible photos fall in each of
many date windows, the dates of the birthdays a person linked, and the calendar entries a person accepted
as an event. Every function takes a session inside ``project_tx``; the eligibility conjuncts are those of
:mod:`src.services.library.memories.eligibility` (``where`` over ``photo_state s`` with their bound
``params``), so no statement here decides eligibility itself.

Statements and the index each uses (the plan tests are ``tests/db/test_occasion_plans.py``):

* ``range_counts``: one ``LATERAL`` count per window, each stopped at ``cap`` rows, over
  ``ix_photo_state_taken (project_id, taken_local DESC, ...)``.
* ``birthday_days``: the partial index on ``calendar_events (person_entity_key) WHERE person_entity_key IS
  NOT NULL`` (the entries a person linked: a few a person), or ``ix_calendar_events_date``; the person's
  ``entity_state`` rows are read by their primary key.
* ``accepted_matches``: ``uq_calendar_matches_match_id (project_id, match_id)`` in key order (a match id is a
  time-ordered uuid, so it is the keyset), then the primary keys of ``calendar_events``,
  ``calendar_sources`` and ``event_details``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from uuid import UUID

from sqlalchemy import text

from src.db.repos.library_memory_reads import and_conjuncts


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

NO_MATCH = UUID(int=0)
"""The keyset position before the first match."""


@dataclass(frozen=True)
class BirthdayDay:
    """A named person's birthday: the month and day of their birth date, or of a linked calendar entry;
    ``year`` is the birth year (only a birth date has one)."""

    person_key: int
    name: str
    month: int
    day: int
    year: int | None = None


@dataclass(frozen=True)
class AcceptedMatch:
    """A calendar entry a person accepted as an event, with the event's own facts. ``visibility`` is the
    provider's word for it; a private entry's summary is never used."""

    match_id: uuid.UUID
    calendar_event_key: int
    event_entity_key: int
    summary: str
    visibility: str
    start_local: dt.datetime
    end_local: dt.datetime
    place_label: str | None
    away_from_home: bool


async def range_counts(
    session: AsyncSession,
    project: uuid.UUID,
    ranges: Sequence[tuple[dt.datetime, dt.datetime]],
    where: Sequence[str],
    params: Mapping[str, Any],
    cap: int,
) -> list[int]:
    """The eligible photos taken in each half-open local window ``[lo, hi)``, in the order of ``ranges``,
    each count stopped at ``cap``."""
    if not ranges:
        return []
    sql = (
        'SELECT r.i, c.n FROM unnest(CAST(:los AS timestamp[]), CAST(:his AS timestamp[])) '  # nosec B608  constant fragments; values are bound
        'WITH ORDINALITY AS r(lo, hi, i) CROSS JOIN LATERAL (SELECT count(*) AS n FROM '
        '(SELECT 1 FROM photo_state s WHERE s.project_id = :project '
        f'AND s.taken_local >= r.lo AND s.taken_local < r.hi{and_conjuncts(where)} LIMIT :cap) '
        'capped) c ORDER BY r.i'
    )
    rows = await session.execute(
        text(sql),
        {
            **params,
            'los': [lo for lo, _hi in ranges],
            'his': [hi for _lo, hi in ranges],
            'project': project,
            'cap': cap,
        },
    )
    counts = {int(r.i): int(r.n) for r in rows}
    return [counts[i + 1] for i in range(len(ranges))]


BIRTH_DATES_SQL = text(
    'SELECT pd.entity_key AS person_key, es.name, pd.birth_month AS month, pd.birth_day AS day, '
    'pd.birth_year AS year FROM person_details pd JOIN entity_state es ON es.entity_key = pd.entity_key '
    'WHERE pd.project_id = :project AND pd.birth_month IS NOT NULL '
    "AND es.kind = 'person' AND es.merged_into IS NULL AND es.name IS NOT NULL AND NOT es.hidden "
    'ORDER BY 1'
)


async def birthday_days(
    session: AsyncSession, project: uuid.UUID, birthday_type: str
) -> list[BirthdayDay]:
    """The distinct ``(person, month, day)`` of the named, shown people with a birth date and of the entries
    of ``birthday_type`` that a person linked to one; one row per person, the birth date winning where a
    person has both. A person merged into another is followed one step for a linked entry, so a link to a
    person merged twice reads as none (it fails closed)."""
    dated = [
        BirthdayDay(**dict(r._mapping))
        for r in await session.execute(BIRTH_DATES_SQL, {'project': project})
    ]
    rows = await session.execute(
        text(
            'SELECT DISTINCT live.entity_key AS person_key, live.name, '
            "date_part('month', ce.start_date)::int AS month, "
            "date_part('day', ce.start_date)::int AS day FROM calendar_events ce "
            'JOIN entity_state link ON link.entity_key = ce.person_entity_key '
            'JOIN entity_state live ON live.entity_key = COALESCE(link.merged_into, link.entity_key) '
            'WHERE ce.project_id = :project AND ce.event_type = :type '
            "AND ce.person_entity_key IS NOT NULL AND ce.status <> 'cancelled' "
            'AND ce.start_date IS NOT NULL '
            "AND live.kind = 'person' AND live.merged_into IS NULL AND live.name IS NOT NULL "
            'AND NOT live.hidden ORDER BY 1, 3, 4'
        ),
        {'project': project, 'type': birthday_type},
    )
    have = {d.person_key for d in dated}
    linked = [BirthdayDay(**dict(r._mapping)) for r in rows if r.person_key not in have]
    return sorted([*dated, *linked], key=lambda d: (d.person_key, d.month, d.day))


async def accepted_matches(
    session: AsyncSession, project: uuid.UUID, after: uuid.UUID, limit: int
) -> list[AcceptedMatch]:
    """A page of the accepted matches of entries of switched-on calendars to events, in match-id order
    after ``after`` (:data:`NO_MATCH` for the first page)."""
    rows = await session.execute(
        text(
            'SELECT cm.match_id, cm.calendar_event_key, cm.event_entity_key, ce.summary, '
            'ce.visibility, d.start_local, d.end_local, d.place_label, d.away_from_home '
            'FROM calendar_matches cm '
            'JOIN calendar_events ce ON ce.calendar_event_key = cm.calendar_event_key '
            'JOIN calendar_sources cs ON cs.source_key = ce.source_key AND cs.enabled '
            'JOIN event_details d ON d.entity_key = cm.event_entity_key '
            "WHERE cm.project_id = :project AND cm.state = 'accepted' AND cm.match_id > :after "
            "AND ce.status <> 'cancelled' ORDER BY cm.match_id LIMIT :limit"
        ),
        {'project': project, 'after': after, 'limit': limit},
    )
    return [AcceptedMatch(**dict(r._mapping)) for r in rows]
