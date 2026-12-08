"""What a region profile activation would touch, read from the record (15b row 40).

One grouped read of the items' region results by the analyser that produced them (a region-stage
analyser is ``(profile name, revision)``), their status and whether a person validated the item's
regions; and the validated-region count from the summary. The service turns them into the impact.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from sqlalchemy import text


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


class ResultGroup(NamedTuple):
    """Items whose region result one region-stage analyser wrote, with one status."""

    profile: str
    revision: str
    status: str
    validated: bool
    n: int


GROUPS_SQL = text(
    'SELECT a.name AS profile, a.version AS revision, r.status, s.region_validated AS validated, '
    'count(*)::bigint AS n '
    'FROM item_region_results r '
    'JOIN analysers a ON a.analyser_id = r.analyser_id '
    'JOIN item_state s ON s.item_key = r.item_key AND s.project_id = r.project_id '
    "WHERE r.project_id = :project AND a.kind = 'region_stage' "
    'GROUP BY a.name, a.version, r.status, s.region_validated'
)
VALIDATED_SQL = text(
    'SELECT coalesce(sum(n), 0)::bigint FROM sum_region_now '
    'WHERE project_id = :project AND region_validated'
)


async def result_groups(session: AsyncSession, project_id: uuid.UUID) -> list[ResultGroup]:
    """The region results of the project's items, grouped (one statement)."""
    rows = await session.execute(GROUPS_SQL, {'project': project_id})
    return [ResultGroup(*row) for row in rows]


async def validated_region_items(session: AsyncSession, project_id: uuid.UUID) -> int:
    """Items whose regions a person (or an import) validated (exact: the summary)."""
    return int((await session.execute(VALIDATED_SQL, {'project': project_id})).scalar_one())


__all__ = ['ResultGroup', 'result_groups', 'validated_region_items']
