"""What a memory is about (``knowledge_graph_plan.md`` sections 6.2 and 8.3): the ``about`` relations the build writes
for each stored memory, from a memory to its person, group, trip, event, holiday and the places its events were at (a
position a photo gave, never an estimate or the camera's clock).

The weight is the subject's share in the memory's pool: the share of the pool's photos a person is in, of those that
show at least two members of a group; a trip, an event, a holiday and a place the share of the evidence there (the
whole, for the memory's own entity). A reader that drops a memory about an excluded person or group reads these rows
(:data:`~src.db.repos.library_memory_reads.NOT_ABOUT_EXCLUDED`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from src.db.repos import graph_entities
from src.services.library.memories.candidate_types import ENTITY_KINDS


if TYPE_CHECKING:
    import uuid
    from collections.abc import Collection

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.services.library.memories.candidate_types import Candidate
    from src.services.library.memories.shots import Pool

LOCATED: Final = 'located'
"""The only basis a place is named for: a photo's own position."""
GROUP_MIN_MEMBERS: Final = 2


@dataclass(frozen=True)
class Subject:
    """An entity a memory is about and the share of the memory's pool it holds."""

    entity_key: int
    weight: float


def share_of(pool: Pool, persons: Collection[int], at_least: int = 1) -> float:
    """The share of the pool's photos that show at least ``at_least`` of ``persons`` (0 for an empty pool)."""
    if not pool.shots:
        return 0.0
    wanted = set(persons)
    seen = sum(1 for s in pool.shots if len(wanted & set(s.people)) >= at_least)
    return seen / len(pool.shots)


async def subjects_of(
    session: AsyncSession, project: uuid.UUID, c: Candidate, pool: Pool
) -> tuple[Subject, ...]:
    """The subjects of the memory of ``c`` made from ``pool``, each entity once with its best weight."""
    found: dict[int, float] = {}

    def add(key: int | None, weight: float) -> None:
        if key is not None and weight > 0:
            found[key] = max(found.get(key, 0.0), weight)

    if c.person_key is not None:
        add(c.person_key, share_of(pool, [c.person_key]))
    for person in c.about_persons:
        add(person, share_of(pool, [person]))
    if c.group_key is not None:
        add(c.group_key, share_of(pool, c.members, GROUP_MIN_MEMBERS))
    if c.kind in ENTITY_KINDS:
        for key in (c.entity_key, *c.joined):
            add(key, 1.0)
    add(c.about_event, 1.0)
    if c.holiday_key is not None:
        add((await graph_entities.holiday_entities(session, project)).get(c.holiday_key), 1.0)
    if c.graph is not None:
        for place, share, basis in c.graph.places:
            if basis == LOCATED:
                add(place, share)
    return tuple(Subject(k, w) for k, w in sorted(found.items()))
