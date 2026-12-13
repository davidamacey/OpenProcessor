"""Does a cluster exist in the partition the project is serving?"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.db.repos import cluster_partitions
from src.services.clustering.assign import serving_partition_id


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


async def serving_cluster_partition(
    session: AsyncSession, *, project: uuid.UUID, target: str, cluster_uid: uuid.UUID
) -> uuid.UUID | None:
    """The serving partition of ``target`` when it holds ``cluster_uid``, else ``None`` (no
    serving partition, or the cluster belongs to another partition). Call inside ``project_tx``."""
    partition_id = await serving_partition_id(session, project=project, target=target)
    if partition_id is None:
        return None
    held = await cluster_partitions.holds_cluster(
        session, partition_id=partition_id, cluster_uid=cluster_uid
    )
    return partition_id if held else None
