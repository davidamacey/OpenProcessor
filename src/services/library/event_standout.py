"""The events and trips of a library that stand out (:mod:`src.domain.event_standout`), read once.

One read of every event and trip of the project (keyset pages of :data:`~src.services.library.memories.candidate_types.PAGE`),
one grouped read of the people in them, then the pure rule over all of them together: the usual day
and the rare places belong to the library, so no event can be judged alone. The memories' event producer
and the Events list both ask here, so there is one rule. The session is inside ``project_tx``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from src.db.repos import library_memory_person_reads as person_reads, library_memory_reads as reads
from src.domain.event_standout import EventFacts, Standout, standouts
from src.services.library.memories.candidate_types import PAGE


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.schemas.curation.memories_profile import StandoutBar

MAX_EVENTS: Final = 200_000
"""The most events and trips one read holds; a larger library fails closed, naming this number."""
PEOPLE_CHUNK: Final = 2_000


class TooManyEventsError(RuntimeError):
    """The library holds more events and trips than :data:`MAX_EVENTS`."""


async def event_rows(session: AsyncSession, project: uuid.UUID, kind: str) -> list[reads.EventRow]:
    """Every event (or trip) of the project, newest first.

    Raises:
        TooManyEventsError: more than :data:`MAX_EVENTS` rows.
    """
    rows: list[reads.EventRow] = []
    after = None
    while True:
        page = await reads.event_rows(session, project, kind, after, PAGE)
        rows.extend(page)
        if len(rows) > MAX_EVENTS:
            msg = f'the library holds more than {MAX_EVENTS} {kind} rows'
            raise TooManyEventsError(msg)
        if len(page) < PAGE:
            return rows
        after = (page[-1].start_local, page[-1].entity_key)


@dataclass(frozen=True)
class Judged:
    """Every trip and event of the project (trips first, each newest first), what the rule read of each
    and the standout of each, by entity key."""

    rows: list[reads.EventRow]
    facts: list[EventFacts]
    found: dict[int, Standout]


async def standouts_of(session: AsyncSession, project: uuid.UUID, bar: StandoutBar) -> Judged:
    """Read the events and trips of the project and judge them."""
    rows = [
        *await event_rows(session, project, 'trip'),
        *await event_rows(session, project, 'event'),
    ]
    people: dict[int, person_reads.EventPeople] = {}
    for start in range(0, len(rows), PEOPLE_CHUNK):
        part = [r.entity_key for r in rows[start : start + PEOPLE_CHUNK]]
        people.update(
            await person_reads.people_of_events(session, project, part, bar.people_min_photos)
        )
    none = person_reads.EventPeople(0, 0)
    facts = [
        EventFacts(
            r.entity_key,
            r.kind,
            r.start_local,
            r.end_local,
            r.photo_count,
            r.away_from_home,
            r.parent_trip_key is not None,
            r.place_label,
            people.get(r.entity_key, none).people,
            people.get(r.entity_key, none).named,
        )
        for r in rows
    ]
    return Judged(rows, facts, standouts(facts, bar))
