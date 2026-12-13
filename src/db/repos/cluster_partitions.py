"""``cluster_partitions`` and the rows of one partition: its clusters and memberships (plan 5.1).

Every function takes a session already inside ``project_tx``; every value is bound.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import text


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.engine import Row
    from sqlalchemy.ext.asyncio import AsyncSession

_PROTOTYPES = text(
    'SELECT pc.cluster_uid, pc.prototypes, cal.body FROM partition_clusters pc '
    'JOIN cluster_partitions cp ON cp.id = pc.partition_id '
    'LEFT JOIN cluster_calibrations cal ON cal.id = cp.calibration_id '
    'WHERE pc.partition_id = :id ORDER BY pc.display_no'
)


async def prototype_rows(session: AsyncSession, partition_id: uuid.UUID) -> Sequence[Row]:
    """``(cluster_uid, prototypes, calibration body)`` of every cluster, in display order."""
    return (await session.execute(_PROTOTYPES, {'id': partition_id})).all()


_HOLDS_CLUSTER = text(
    'SELECT 1 FROM partition_clusters WHERE partition_id = :p AND cluster_uid = :u'
)


async def holds_cluster(
    session: AsyncSession, *, partition_id: uuid.UUID, cluster_uid: uuid.UUID
) -> bool:
    """Whether the partition has a cluster with this uid (``partition_clusters`` by its key)."""
    row = await session.execute(_HOLDS_CLUSTER, {'p': partition_id, 'u': cluster_uid})
    return row.first() is not None
