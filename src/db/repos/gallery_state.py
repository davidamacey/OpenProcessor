"""``entity_state``, ``membership_state`` and ``face_state``: their writers.

Every function takes a session inside ``project_tx`` and never commits; the caller holds the
locks in the plan's order (15a section 7): the entities (rank 4), then the photos (rank 5), then
the faces (rank 7). Each writer loads the live claims and machine edges of its subjects by set,
folds them (:mod:`src.domain.fold_entity`, :mod:`src.domain.fold_face`) and writes the rows that
differ (``IS DISTINCT FROM``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy import select

from src.db.models.gallery import EntityState
from src.db.repos.upserts import any_of


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.entities import EntityRef


async def store_entity_states(
    session: AsyncSession, project: uuid.UUID, entity_keys: Sequence[int]
) -> int:
    """Refold the entities and, after a keyword rename, their descendants; the rows changed. A
    second keyword of one name under one parent raises the ``IntegrityError`` of
    ``uq_entity_state_keyword``."""
    raise NotImplementedError('GF step 4')


async def store_memberships(
    session: AsyncSession, project: uuid.UUID, pairs: Sequence[tuple[int, int]]
) -> int:
    """Refold each (entity, photo) pair: the newest live ``member_added``/``member_removed`` wins,
    else a machine edge of subject ``photo`` gives ``source = 'machine'``; a human removal beats a
    machine edge. ``member_count`` moves by the signed change under the entity lock. The rows
    changed."""
    raise NotImplementedError('GF step 4')


async def refresh_membership(
    session: AsyncSession, project: uuid.UUID, entity_key: int, photo_keys: Sequence[int]
) -> int:
    """After a machine writer replaced the photo edges of ``entity_key``: refold those pairs. The
    caller holds the entity (rank 4), then the photos (rank 5)."""
    raise NotImplementedError('GF step 4')


async def create_machine_entity(
    session: AsyncSession, project: uuid.UUID, kind: str, name: str, body: Mapping[str, Any]
) -> EntityRef:
    """Insert an entity a machine made (a keyword read from a file, a place) and its state row with
    the stored ``name``, the base its human claims override. ``body`` holds the identity columns
    the machine sets: ``analyser_id`` (required), ``geonames_id``, ``cluster_uid``."""
    raise NotImplementedError('GF step 4')


async def store_face_states(
    session: AsyncSession, project: uuid.UUID, face_keys: Sequence[int]
) -> int:
    """Refold the faces from their claims and edges (with the analyser names); the rows changed. A
    new face folds to ``unassigned``."""
    raise NotImplementedError('GF step 5')


async def entity_revisions(
    session: AsyncSession, project: uuid.UUID, entity_keys: Iterable[int]
) -> dict[int, int]:
    """``entity_state.revision`` of each entity that has a row (the primary key): what an act's
    ``expected_revision`` is compared with, read under the entity lock."""
    wanted = sorted(set(entity_keys))
    if not wanted:
        return {}
    rows = await session.execute(
        select(EntityState.entity_key, EntityState.revision).where(
            EntityState.project_id == project, any_of(EntityState.entity_key, wanted)
        )
    )
    return {r.entity_key: r.revision for r in rows}
