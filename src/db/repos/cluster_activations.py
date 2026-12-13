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
