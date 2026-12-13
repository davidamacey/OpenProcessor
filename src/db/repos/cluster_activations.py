"""``cluster_activations`` and its event log: which partition each key serves (plan 15a 7, 15b 6.7).

Every function takes a session already inside ``project_tx``; every value is bound. The OCC
decision (what the caller saw, what a zero-row answer means) stays in
``src.services.clustering.activation``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy import text


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping

    from sqlalchemy.engine import Row
    from sqlalchemy.ext.asyncio import AsyncSession

_SERVING_PARTITION = text(
    'SELECT serving_partition_id FROM cluster_activations WHERE project_id = :p '
    'AND target = :t AND level = :l ORDER BY updated_at DESC LIMIT 1'
)


async def serving_partition_id(
    session: AsyncSession, *, project: uuid.UUID, target: str, level: str
) -> Any:
    """The serving partition of the newest activation of ``target`` at ``level``, or ``None``."""
    row = await session.execute(_SERVING_PARTITION, {'p': project, 't': target, 'l': level})
    return row.scalar_one_or_none()


_READY_PARTITION = text(
    'SELECT target, level, embedding_field, status, project_id = :p '
    'FROM cluster_partitions WHERE id = :id'
)
_GET = text(
    'SELECT serving_partition_id, pending_partition_id, revision FROM '
    'cluster_activations WHERE project_id = :p AND target = :t '
    'AND level = :l AND embedding_field = :f'
)
_INSERT_FIRST = text(
    'INSERT INTO cluster_activations (project_id, target, level, embedding_field, '
    'serving_partition_id, pending_partition_id, updated_by) VALUES (:p, :t, :l, :f, '
    ':new, :new, :by) ON CONFLICT ON CONSTRAINT uq_cluster_activations_served_key '
    'DO NOTHING RETURNING 1'
)
_SET_PENDING = text(
    'UPDATE cluster_activations SET pending_partition_id = :new, '
    'revision = revision + 1, updated_at = now(), updated_by = :by '
    'WHERE project_id = :p AND target = :t AND level = :l '
    'AND embedding_field = :f AND serving_partition_id = :serving '
    'AND revision = :rev RETURNING revision'
)
_INSERT_EVENT = text(
    'INSERT INTO cluster_activation_events (project_id, target, level, embedding_field, '
    'from_partition_id, to_partition_id, reason, by) VALUES (:p, :t, :l, :f, :old, :new, '
    ':reason, :by)'
)
_FLIP = text(
    'UPDATE cluster_activations SET serving_partition_id = pending_partition_id, '
    'pending_partition_id = NULL, updated_at = now() '
    'WHERE project_id = :p AND target = :t AND level = :l '
    'AND embedding_field = :f AND pending_partition_id = :id RETURNING 1'
)


async def partition_key_row(
    session: AsyncSession, project: uuid.UUID, partition_id: uuid.UUID
) -> Row | None:
    """``(target, level, embedding_field, status, in the project)`` of the partition."""
    return (await session.execute(_READY_PARTITION, {'id': partition_id, 'p': project})).first()


async def get_row(
    session: AsyncSession, *, project: uuid.UUID, target: str, level: str, embedding_field: str
) -> Row | None:
    """``(serving, pending, revision)`` of the key's activation."""
    params = {'p': project, 't': target, 'l': level, 'f': embedding_field}
    return (await session.execute(_GET, params)).first()


async def insert_first(
    session: AsyncSession, key: Mapping[str, Any], new: uuid.UUID, by: str
) -> bool:
    """The first activation of a key (serving and pending at once); ``False`` when another won."""
    inserted = await session.execute(_INSERT_FIRST, {**key, 'new': new, 'by': by})
    return inserted.first() is not None


async def set_pending(
    session: AsyncSession,
    key: Mapping[str, Any],
    *,
    new: uuid.UUID,
    by: str,
    serving: uuid.UUID | None,
    revision: int | None,
) -> Any:
    """Move the pending partition if the serving one and the revision are what the caller saw;
    the new revision, or ``None`` when zero rows matched."""
    updated = await session.execute(
        _SET_PENDING, {**key, 'new': new, 'by': by, 'serving': serving, 'rev': revision}
    )
    return updated.scalar_one_or_none()


async def insert_event(
    session: AsyncSession,
    key: Mapping[str, Any],
    *,
    old: uuid.UUID | None,
    new: uuid.UUID,
    reason: str,
    by: str,
) -> None:
    await session.execute(
        _INSERT_EVENT, {**key, 'old': old, 'new': new, 'reason': reason, 'by': by}
    )


async def flip_pending(
    session: AsyncSession,
    *,
    project: uuid.UUID,
    target: str,
    level: str,
    embedding_field: str,
    partition_id: uuid.UUID,
) -> bool:
    """Serving takes the pending partition when it is still ``partition_id``."""
    flipped = await session.execute(
        _FLIP,
        {'p': project, 't': target, 'l': level, 'f': embedding_field, 'id': partition_id},
    )
    return flipped.first() is not None
