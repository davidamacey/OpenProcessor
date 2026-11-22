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

from sqlalchemy import insert, select

from src.db.models.gallery import Entity, EntityState
from src.db.repos.upserts import any_of


if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class EntityRef:
    entity_key: int
    entity_id: str
    """The wire id (``album_id``, ``keyword_id``, ``person_id``)."""


async def create_entity(session: AsyncSession, project: uuid.UUID, kind: str) -> EntityRef:
    """Insert the identity row a person's ``entity_created`` claim then names."""
    row = (
        await session.execute(
            insert(Entity)
            .values(project_id=project, kind=kind)
            .returning(Entity.entity_key, Entity.entity_id)
        )
    ).one()
    return EntityRef(row.entity_key, str(row.entity_id))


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


async def entity_keys_by_id(
    session: AsyncSession, project: uuid.UUID, entity_ids: Sequence[str]
) -> dict[str, int]:
    """The key of each wire id that names an entity of the project (``uq_entities_entity_id``),
    keyed by the id as given; an unknown id is absent. One read for the whole set."""
    wanted = {uuid.UUID(e): e for e in entity_ids}
    if not wanted:
        return {}
    rows = await session.execute(
        select(Entity.entity_id, Entity.entity_key).where(
            Entity.project_id == project, any_of(Entity.entity_id, sorted(wanted))
        )
    )
    return {wanted[r.entity_id]: r.entity_key for r in rows}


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
