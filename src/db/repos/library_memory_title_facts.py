"""The places and the named people of a page of memories, in one statement each (the phone's title facts).

A memory's photos are its ``membership_state`` rows joined to ``photo_state`` under the eligibility conjuncts of
:mod:`src.services.library.memories.eligibility`, so a hidden photo or a blocked person is in none of the facts.
Every function takes a session inside ``project_tx`` and the page's memory keys: one statement per page, never
one per memory (the plan tests are ``tests/db/test_memory_title_facts_plans.py``).

* ``places_of`` (M1): ``membership_state`` by ``entity_key`` (its primary key), the primary key of ``photo_state``
  and of ``photo_places``; grouped per memory by town, region and country, a town first, then the most photos.
* ``people_of`` (M2): the same members, then ``ix_faces_photo_key`` and the primary keys of ``face_state`` and
  ``entity_state``; a photo counts once for a person however many of their faces it holds.

PostgreSQL 18, window functions in a subquery to keep the top rows per group:
https://www.postgresql.org/docs/18/tutorial-window.html
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import text

from src.db.repos.library_memory_reads import OWNING, and_conjuncts


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

TOP: Final = 3
MAX_FACES: Final = 1_000
_MEMBERS: Final = (
    'FROM membership_state m JOIN photo_state s ON s.photo_key = m.subject_key '
    "WHERE m.entity_key = ANY(CAST(:entities AS bigint[])) AND m.project_id = :project AND m.subject_kind = 'photo'"
)


@dataclass(frozen=True)
class PlaceOfMemory:
    memory_key: int
    locality: str | None
    admin1: str | None
    country_code: str | None
    n: int


@dataclass(frozen=True)
class PersonOfMemory:
    memory_key: int
    name: str
    n: int


def places_sql(where: Sequence[str]) -> str:
    """M1 over the members that pass ``where``: the top :data:`TOP` places of each memory."""
    return (
        'SELECT g.entity_key, g.locality, g.admin1, g.country_code, g.n FROM ('  # nosec B608  constant fragments; values are bound
        'SELECT m.entity_key, pp.locality, pp.admin1, pp.country_code, count(*) AS n, '
        'row_number() OVER (PARTITION BY m.entity_key ORDER BY (pp.locality IS NULL), count(*) DESC, '
        'pp.locality, pp.admin1, pp.country_code) AS rk '
        'FROM membership_state m JOIN photo_state s ON s.photo_key = m.subject_key '
        'JOIN photo_places pp ON pp.photo_key = s.photo_key AND pp.project_id = s.project_id '
        "WHERE m.entity_key = ANY(CAST(:entities AS bigint[])) AND m.project_id = :project AND m.subject_kind = 'photo' "
        f'AND (pp.locality IS NOT NULL OR pp.admin1 IS NOT NULL OR pp.country_code IS NOT NULL){and_conjuncts(where)} '
        'GROUP BY m.entity_key, pp.locality, pp.admin1, pp.country_code) g '
        'WHERE g.rk <= :top ORDER BY g.entity_key, g.rk'
    )


def people_sql(where: Sequence[str]) -> str:
    """M2 over the members that pass ``where``: the top :data:`TOP` named people of each memory."""
    return (
        'SELECT g.entity_key, g.name, g.n FROM ('  # nosec B608  constant fragments; values are bound
        'SELECT p.entity_key, es.name, count(DISTINCT p.photo_key) AS n, '
        'row_number() OVER (PARTITION BY p.entity_key ORDER BY count(DISTINCT p.photo_key) DESC, '
        'es.name, es.entity_key) AS rk '
        f'FROM (SELECT m.entity_key, s.photo_key {_MEMBERS}{and_conjuncts(where)}) p '
        'CROSS JOIN LATERAL (SELECT fs.person_entity_key FROM faces f '
        'JOIN face_state fs ON fs.face_key = f.face_key AND fs.person_state = ANY(:owning) '
        'WHERE f.photo_key = p.photo_key LIMIT :max_faces) pf '
        'JOIN entity_state es ON es.entity_key = pf.person_entity_key '
        "WHERE es.kind = 'person' AND es.name IS NOT NULL AND es.merged_into IS NULL AND NOT es.hidden "
        'GROUP BY p.entity_key, es.entity_key, es.name) g '
        'WHERE g.rk <= :top ORDER BY g.entity_key, g.rk'
    )


async def places_of(
    session: AsyncSession,
    project: uuid.UUID,
    memory_keys: Sequence[int],
    where: Sequence[str],
    params: Mapping[str, Any],
) -> list[PlaceOfMemory]:
    """The top places of each memory among ``memory_keys`` (empty for none), best first within a memory."""
    if not memory_keys:
        return []
    rows = await session.execute(
        text(places_sql(where)),
        {**params, 'project': project, 'entities': sorted(set(memory_keys)), 'top': TOP},
    )
    return [
        PlaceOfMemory(r.entity_key, r.locality, r.admin1, r.country_code, int(r.n)) for r in rows
    ]


async def people_of(
    session: AsyncSession,
    project: uuid.UUID,
    memory_keys: Sequence[int],
    where: Sequence[str],
    params: Mapping[str, Any],
) -> list[PersonOfMemory]:
    """The top named people of each memory among ``memory_keys`` (empty for none), best first within a memory."""
    if not memory_keys:
        return []
    rows = await session.execute(
        text(people_sql(where)),
        {
            **params,
            'project': project,
            'entities': sorted(set(memory_keys)),
            'top': TOP,
            'owning': list(OWNING),
            'max_faces': MAX_FACES,
        },
    )
    return [PersonOfMemory(r.entity_key, r.name, int(r.n)) for r in rows]
