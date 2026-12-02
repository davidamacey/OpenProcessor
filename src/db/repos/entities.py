"""The identity rows of albums, keywords, people and the other entities: create, lock, look up.

Every function takes a session inside ``project_tx`` and never commits. An ``entities`` row never
changes; its name, hierarchy and album fields are claims folded into ``entity_state``
(:mod:`src.db.repos.gallery_state`). The lock is rank 4 of the lock order (15a section 7): after
the operation row, before the photos.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import ARRAY, BigInteger, bindparam, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.config.advisory_locks import LIBRARY_KEYWORD_NAME
from src.db.models.gallery import Entity, EntityState
from src.db.repos.upserts import any_of


if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

# The keywords and every keyword under them (ix_entity_state_parent_key per level); UNION stops at a
# parent cycle.
_SUBTREE = text(
    """WITH RECURSIVE sub(entity_key) AS (
  SELECT unnest(CAST(:keys AS bigint[]))
  UNION
  SELECT s.entity_key FROM entity_state s JOIN sub ON s.parent_key = sub.entity_key
  WHERE s.kind = 'keyword'
)
SELECT entity_key FROM sub ORDER BY entity_key"""
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))


@dataclass(frozen=True)
class EntityRef:
    entity_key: int
    entity_id: str
    """The wire id (``album_id``, ``keyword_id``, ``person_id``)."""


ENTITY_NAMESPACE = uuid.UUID('4d7c2e19-8a3b-5f60-9c41-2b8e6d0a7f35')
"""The namespace of the wire ids a person's act derives from its operation (:func:`create_entity`)."""


def entity_id_for(op_id: str, slot: str = '') -> uuid.UUID:
    """The wire id the operation ``op_id`` gives the entity it creates in ``slot`` (``''`` for an
    act that creates one): the same on every chunk and every resume of the act."""
    return uuid.uuid5(ENTITY_NAMESPACE, f'{op_id}/{slot}')


async def create_entity(
    session: AsyncSession, project: uuid.UUID, kind: str, *, op_id: str, slot: str = ''
) -> EntityRef:
    """The identity row a person's ``entity_created`` claim then names, created once per operation
    and slot: its wire id is derived from them, so a later chunk or a resumed act finds the row the
    first one made (``uq_entities_entity_id``) instead of making another. A row of that id with
    another kind is refused (``NoResultFound``)."""
    entity_id = entity_id_for(op_id, slot)
    await session.execute(
        pg_insert(Entity)
        .values(project_id=project, kind=kind, entity_id=entity_id)
        .on_conflict_do_nothing(index_elements=['project_id', 'entity_id'])
    )
    key = (
        await session.execute(
            select(Entity.entity_key).where(
                Entity.project_id == project, Entity.entity_id == entity_id, Entity.kind == kind
            )
        )
    ).scalar_one()
    return EntityRef(key, str(entity_id))


async def lock_entities(session: AsyncSession, entity_keys: Iterable[int]) -> list[int]:
    """``FOR NO KEY UPDATE`` on the entities, in key order (rank 4). The keys still there: a
    missing one was erased meanwhile (the caller skips it or answers 404)."""
    wanted = sorted(set(entity_keys))
    if not wanted:
        return []
    rows = await session.execute(
        select(Entity.entity_key)
        .where(any_of(Entity.entity_key, wanted))
        .order_by(Entity.entity_key)
        .with_for_update(key_share=True)
    )
    return [r.entity_key for r in rows]


async def keyword_subtree(session: AsyncSession, keys: Iterable[int]) -> list[int]:
    """The keys and every keyword below them, ascending: what a keyword rename or move locks
    (rank 4) before anything else, since it refolds the descendants' paths."""
    wanted = sorted(set(keys))
    if not wanted:
        return []
    return [r.entity_key for r in await session.execute(_SUBTREE, {'keys': wanted})]


async def entity_keys_by_id(
    session: AsyncSession, project: uuid.UUID, entity_ids: Sequence[str]
) -> dict[str, int]:
    """The key of each wire id that names an entity of the project (``uq_entities_entity_id``),
    keyed by the id as given; an unknown id is absent. One read for the whole set. A malformed id
    raises ``ValueError``: a route validates its ids (the wire model) before it calls this."""
    wanted = {uuid.UUID(e): e for e in entity_ids}
    if not wanted:
        return {}
    rows = await session.execute(
        select(Entity.entity_id, Entity.entity_key).where(
            Entity.project_id == project, any_of(Entity.entity_id, sorted(wanted))
        )
    )
    return {wanted[r.entity_id]: r.entity_key for r in rows}


_LOCK_KEYWORD_NAME = text(
    f'SELECT pg_advisory_xact_lock({LIBRARY_KEYWORD_NAME}, '  # nosec B608  an int constant
    "hashtext(CAST(:p AS text) || ':' || coalesce(CAST(:parent AS text), '') || ':' || :name))"
)


async def lock_keyword_name(
    session: AsyncSession, project: uuid.UUID, name_key: str, parent_key: int | None
) -> None:
    """Hold the lock of the name ``name_key`` under ``parent_key`` to the end of the transaction. Taken
    before :func:`keyword_key_by_name`, it makes two writers of one name check one after the other:
    the second waits for the first to commit, so its check reads the first's keyword."""
    await session.execute(
        _LOCK_KEYWORD_NAME, {'p': project, 'parent': parent_key, 'name': name_key}
    )


async def keyword_key_by_name(
    session: AsyncSession, project: uuid.UUID, name_key: str, parent_key: int | None
) -> int | None:
    """The keyword already named ``name_key`` under ``parent_key`` (``None``: the top level), served
    by ``uq_entity_state_keyword``; the parent is compared with ``=`` or ``IS NULL``, which the
    index serves, never ``IS NOT DISTINCT FROM``, which it does not."""
    parent = (
        EntityState.parent_key.is_(None)
        if parent_key is None
        else EntityState.parent_key == parent_key
    )
    return (
        await session.execute(
            select(EntityState.entity_key).where(
                EntityState.project_id == project,
                EntityState.kind == 'keyword',
                parent,
                EntityState.name_key == name_key,
            )
        )
    ).scalar_one_or_none()
