"""The set reads behind the facts the library serves of the graph (``knowledge_graph_plan.md`` sections 9 and 12): a
person's "often with" and groups, the labels of what a memory is about. Every function takes a session already inside
``project_tx``; reads are by set or by a bounded top-N, never one statement per row. The statement and the index each
uses:

* G13 :func:`often_with`: the person's ``with`` rows (``ix_entity_relations_src``), the other person's ``entities`` and
  ``entity_state`` rows by primary key; at most the person's degree is read, the top ``limit`` by weight are kept.
* G14 :func:`groups_of_person`: the person's ``member`` rows (``ix_entity_relations_dst``), each group's
  ``group_details`` and ``entities`` rows by primary key, a probe of the group's ``member`` rows (the primary key
  prefix) for an excluded member.
* :func:`group_members`: the ``member`` rows of a set of groups (the primary key prefix), each member's ``entities`` and
  ``entity_state`` rows by primary key.
* :func:`entity_labels`: ``entities`` and ``entity_state`` by primary key for a set of keys.

A person who is excluded (a ``block`` or ``hide`` rule), merged into another or hidden is never read as a fact.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, NamedTuple

from sqlalchemy import ARRAY, BigInteger, bindparam, text
from sqlalchemy.dialects.postgresql import UUID

from src.domain.graph_served import GROUPS_MAX, OFTEN_WITH_MAX


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Collection, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

MAX_KEYS: Final = 100
"""The most groups or entities one statement is given: a page of facts is a handful, never a library."""
_KEYS = ARRAY(BigInteger())
_P = bindparam('p', type_=UUID(as_uuid=True))

# G13: the persons most often with ``:person``, never an excluded, merged or hidden one
OFTEN_WITH_SQL = text(
    'SELECT en.entity_id AS person_id, es.name, r.n_days, r.last_at '
    'FROM entity_relations r JOIN entity_state es ON es.entity_key = r.dst_key '
    'JOIN entities en ON en.entity_key = r.dst_key '
    "WHERE r.project_id = :p AND r.relation = 'with' AND r.src_key = :person "
    'AND r.dst_key <> ALL(:excluded) AND es.merged_into IS NULL AND NOT es.hidden '
    'ORDER BY r.weight DESC, r.dst_key LIMIT :n'
).bindparams(_P, bindparam('person'), bindparam('excluded', type_=_KEYS))

# G14: the groups ``:person`` is a member of that have no excluded member, most days first
GROUPS_OF_PERSON_SQL = text(
    'SELECT r.src_key AS group_key, en.entity_id AS group_id, d.n_days '
    'FROM entity_relations r JOIN group_details d ON d.entity_key = r.src_key '
    'JOIN entities en ON en.entity_key = r.src_key '
    "WHERE r.project_id = :p AND r.relation = 'member' AND r.dst_key = :person "
    "AND NOT EXISTS (SELECT 1 FROM entity_relations m WHERE m.project_id = :p AND m.relation = 'member' "
    'AND m.src_key = r.src_key AND m.dst_key = ANY(:excluded)) '
    'ORDER BY d.n_days DESC, r.src_key DESC LIMIT :n'
).bindparams(_P, bindparam('person'), bindparam('excluded', type_=_KEYS))

# the members of a set of groups, each live and not hidden, by name
GROUP_MEMBERS_SQL = text(
    'SELECT m.src_key AS group_key, en.entity_id AS person_id, es.name '
    'FROM entity_relations m JOIN entity_state es ON es.entity_key = m.dst_key '
    'JOIN entities en ON en.entity_key = m.dst_key '
    "WHERE m.project_id = :p AND m.relation = 'member' AND m.src_key = ANY(:groups) "
    'AND es.merged_into IS NULL AND NOT es.hidden '
    'ORDER BY m.src_key, (es.name IS NULL), es.name, m.dst_key'
).bindparams(_P, bindparam('groups', type_=_KEYS))


# the identity and the name of each entity of a set
ENTITY_LABELS_SQL = text(
    'SELECT en.entity_key, en.entity_id, en.kind, COALESCE(es.name, en.machine_name) AS name, pd.place_key '
    'FROM entities en LEFT JOIN entity_state es ON es.entity_key = en.entity_key '
    'LEFT JOIN place_details pd ON pd.entity_key = en.entity_key '
    'WHERE en.project_id = :p AND en.entity_key = ANY(:keys)'
).bindparams(_P, bindparam('keys', type_=_KEYS))


class OftenWith(NamedTuple):
    person_id: uuid.UUID
    name: str | None
    n_days: int
    last_at: dt.datetime | None


class PersonGroup(NamedTuple):
    group_key: int
    group_id: uuid.UUID
    n_days: int


class GroupMember(NamedTuple):
    group_key: int
    person_id: uuid.UUID
    name: str | None


class EntityLabel(NamedTuple):
    entity_key: int
    entity_id: uuid.UUID
    kind: str
    name: str | None
    place_key: str | None
    """The library place key (``locality:<id>``) of a gazetteer place; null for any other entity."""


def _bounded(keys: Collection[int], what: str) -> list[int]:
    if len(keys) > MAX_KEYS:
        msg = f'at most {MAX_KEYS} {what} at a time, not {len(keys)}'
        raise ValueError(msg)
    return sorted(set(keys))


async def often_with(
    session: AsyncSession,
    project: uuid.UUID,
    person_key: int,
    excluded: Collection[int],
    limit: int = OFTEN_WITH_MAX,
) -> list[OftenWith]:
    """G13: the persons most often with ``person_key`` (top ``limit`` by weight), never an excluded, merged or hidden
    one."""
    rows = await session.execute(
        OFTEN_WITH_SQL,
        {'p': project, 'person': person_key, 'excluded': sorted(excluded), 'n': limit},
    )
    return [OftenWith(r.person_id, r.name, int(r.n_days), r.last_at) for r in rows]


async def groups_of_person(
    session: AsyncSession,
    project: uuid.UUID,
    person_key: int,
    excluded: Collection[int],
    limit: int = GROUPS_MAX,
) -> list[PersonGroup]:
    """G14: the groups ``person_key`` is a member of that have no excluded member, most days first (top ``limit``)."""
    rows = await session.execute(
        GROUPS_OF_PERSON_SQL,
        {'p': project, 'person': person_key, 'excluded': sorted(excluded), 'n': limit},
    )
    return [PersonGroup(int(r.group_key), r.group_id, int(r.n_days)) for r in rows]


async def group_members(
    session: AsyncSession, project: uuid.UUID, group_keys: Sequence[int]
) -> list[GroupMember]:
    """The live, visible members of each of the groups, named members first.

    Raises:
        ValueError: more than :data:`MAX_KEYS` groups.
    """
    keys = _bounded(group_keys, 'groups')
    if not keys:
        return []
    rows = await session.execute(GROUP_MEMBERS_SQL, {'p': project, 'groups': keys})
    return [GroupMember(int(r.group_key), r.person_id, r.name) for r in rows]


async def entity_labels(
    session: AsyncSession, project: uuid.UUID, entity_keys: Sequence[int]
) -> list[EntityLabel]:
    """The wire id, kind, name and (for a gazetteer place) place key of each of the entities (a person's name, else the name a machine gave); a key that
    is not an entity of the project is absent.

    Raises:
        ValueError: more than :data:`MAX_KEYS` entities.
    """
    keys = _bounded(entity_keys, 'entities')
    if not keys:
        return []
    rows = await session.execute(ENTITY_LABELS_SQL, {'p': project, 'keys': keys})
    return [EntityLabel(int(r.entity_key), r.entity_id, r.kind, r.name, r.place_key) for r in rows]
