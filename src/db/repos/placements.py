"""A new item's place in the serving partition (15c S6, ingest placement).

``insert_memberships`` writes the membership rows inside the ingest group's transaction. A ready partition's
immutability trigger guards only ``UPDATE`` and ``DELETE``, so an insert into the serving partition is
allowed; the row is the item's, keyed ``(partition_id, subject_key)``, and a second placement of the same
item (a retry of the group) writes nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.db.models.clustering import ClusterMembership


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class NewMembership:
    partition_id: uuid.UUID
    item_key: int
    cluster_uid: uuid.UUID | None
    state: str
    score: float
    margin: float


async def insert_memberships(
    session: AsyncSession, project_id: uuid.UUID, rows: Sequence[NewMembership]
) -> int:
    """Insert the memberships (one statement); the rows written."""
    if not rows:
        return 0
    result = await session.execute(
        pg_insert(ClusterMembership)
        .values(
            [
                {
                    'partition_id': r.partition_id,
                    'project_id': project_id,
                    'subject_key': r.item_key,
                    'cluster_uid': r.cluster_uid,
                    'state': r.state,
                    'score': r.score,
                    'margin': r.margin,
                }
                for r in rows
            ]
        )
        .on_conflict_do_nothing(index_elements=['partition_id', 'subject_key'])
        .execution_options(preserve_rowcount=True)
    )
    return int(result.rowcount)  # type: ignore[attr-defined]  # a DML result
