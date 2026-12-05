"""What the memories knowledge graph says of the events that are judged for standing out
(``docs/design/photo_library/knowledge_graph_plan.md`` section 8.1): a first visit, a reunion, a group at the
event, an occasion. One set read of each kind per chunk of events (:mod:`src.db.repos.graph_trigger_reads`, never
one statement per event), then the pure rules of :mod:`src.domain.graph_triggers`.

A person or group under an exclusion rule is never a fact: the reads drop them as the rules stand now, so a rule
added after a build still counts. The session is inside ``project_tx``. A library the graph has not been built for
has no relations, so every fact is 0 and the events are judged as before.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final

from src.db.repos import graph_trigger_reads as reads, library_memory_person_reads as person_reads
from src.domain.graph_triggers import first_place, group_term, occasion_term, reunited
from src.domain.library_events import TRIP_KM


if TYPE_CHECKING:
    import uuid
    from collections.abc import Collection, Iterable, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.library_memory_reads import EventRow
    from src.domain.graph_model import HomeModel
    from src.schemas.curation.memories_profile import MemoriesProfileBody

CHUNK: Final = 2_000
"""Events per set of reads."""
SECONDS_PER_DAY: Final = 86_400.0


@dataclass(frozen=True)
class GraphFacts:
    """The graph's facts of one event: the four term values, and what a title or the stored reasons name."""

    first_place: float = 0.0
    reunion: float = 0.0
    group_present: float = 0.0
    occasion: float = 0.0
    reunion_persons: tuple[int, ...] = ()
    """The important persons who are together again (their names title the memory when they are named)."""
    first_name: str | None = None
    first_basis: str | None = None
    """The name of the place first visited and how the position was known."""
    places: tuple[tuple[int, float, str | None], ...] = field(default=())
    """``(place entity key, share of the event's evidence, basis)`` of each place the event is at."""

    def terms(self) -> dict[str, float]:
        """The graph terms that fired (more than 0) with their values: the ``reasons`` a memory stores."""
        fired = {
            'first': self.first_place,
            'reunion': self.reunion,
            'group': self.group_present,
            'occasion': self.occasion,
        }
        return {name: value for name, value in fired.items() if value > 0}


def merged(found: Iterable[GraphFacts]) -> GraphFacts:
    """The facts of a run of events that make one memory: the strongest of each term, the first visit with the
    greater term, the persons and places of every event (a place once, the share the best)."""
    parts = list(found)
    first = max(parts, key=lambda f: f.first_place, default=GraphFacts())
    places: dict[int, tuple[float, str | None]] = {}
    for f in parts:
        for key, share, basis in f.places:
            if key not in places or share > places[key][0]:
                places[key] = (share, basis)
    return GraphFacts(
        first_place=first.first_place,
        reunion=max((f.reunion for f in parts), default=0.0),
        group_present=max((f.group_present for f in parts), default=0.0),
        occasion=max((f.occasion for f in parts), default=0.0),
        reunion_persons=tuple(sorted({p for f in parts for p in f.reunion_persons})),
        first_name=first.first_name,
        first_basis=first.first_basis,
        places=tuple((k, share, basis) for k, (share, basis) in sorted(places.items())),
    )


async def _reunited(
    session: AsyncSession,
    project: uuid.UUID,
    chunk: Sequence[EventRow],
    important: Collection[int],
    excluded: Collection[int],
    groups: Collection[int],
    floor_days: int,
) -> tuple[dict[int, list[int]], set[int]]:
    """Per event the important persons together again, and the events a group is together again at."""
    starts = {r.entity_key: r.start_local for r in chunk}
    keys = list(starts)
    people = [
        (who, event, ended)
        for who, event, ended in await reads.reunions(
            session, project, 'present_at', keys, excluded, floor_days
        )
        if who in important
    ]
    crowds = [
        (who, event, ended)
        for who, event, ended in await reads.reunions(
            session, project, 'gathered_at', keys, excluded, floor_days
        )
        if who in groups
    ]
    medians = {
        **await reads.gap_medians(
            session, project, 'present_at', sorted({w for w, _e, _d in people})
        ),
        **await reads.gap_medians(
            session, project, 'gathered_at', sorted({w for w, _e, _d in crowds})
        ),
    }
    persons: dict[int, list[int]] = {}
    for who, event, ended in people:
        gap = (starts[event] - ended).total_seconds() / SECONDS_PER_DAY
        if reunited(gap, medians.get(who), floor_days):
            persons.setdefault(event, []).append(who)
    grouped = {
        event
        for who, event, ended in crowds
        if reunited(
            (starts[event] - ended).total_seconds() / SECONDS_PER_DAY, medians.get(who), floor_days
        )
    }
    return persons, grouped


async def graph_facts(
    session: AsyncSession,
    project: uuid.UUID,
    rows: Sequence[EventRow],
    profile: MemoriesProfileBody,
    excluded: Collection[int],
    home: HomeModel | None,
) -> dict[int, GraphFacts]:
    """The graph facts of each event of ``rows`` (a trip has none: no ``at``, ``present_at`` or ``gathered_at``
    row points at it); an event with no relation is absent."""
    events = [r for r in rows if r.kind == 'event']
    if not events:
        return {}
    floor = profile.standout.reunion_gap_days
    important = {
        p.person_key
        for p in await person_reads.important_people(
            session, project, profile.minimums.person_photos, profile.graph.person_min_days
        )
    }
    out: dict[int, GraphFacts] = {}
    for start in range(0, len(events), CHUNK):
        chunk = events[start : start + CHUNK]
        keys = [r.entity_key for r in chunk]
        places = await reads.event_places(session, project, keys)
        gathered: dict[int, list[reads.GroupAt]] = {}
        for g in await reads.groups_at(session, project, keys, excluded):
            gathered.setdefault(g.event_key, []).append(g)
        occasions = await reads.occasions_at(session, project, keys, excluded)
        persons, regrouped = await _reunited(
            session,
            project,
            chunk,
            important,
            excluded,
            {g.group_key for found in gathered.values() for g in found},
            floor,
        )
        for r in chunk:
            at = places.get(r.entity_key, [])
            first = first_place(r.start_local.date(), [p.sight for p in at], home, TRIP_KM)
            groups_here = gathered.get(r.entity_key, [])
            facts = GraphFacts(
                first_place=0.0 if first is None else first.term,
                reunion=1.0 if r.entity_key in persons or r.entity_key in regrouped else 0.0,
                group_present=max(
                    (group_term(g.weight, g.member_count) for g in groups_here), default=0.0
                ),
                occasion=occasion_term(occasions.get(r.entity_key, [])),
                reunion_persons=tuple(sorted(persons.get(r.entity_key, []))),
                first_name=None if first is None else first.name,
                first_basis=None if first is None else first.basis,
                places=tuple((p.place_entity, p.weight, p.sight.basis) for p in at if p.depth == 0),
            )
            if facts != GraphFacts():
                out[r.entity_key] = facts
    return out
