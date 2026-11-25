"""What a library shows of a near-duplicate group: the members whose photo is not trashed or hidden.

The near-duplicate routes are shared with a workspace and read members by key. This read counts a
group's shown members and picks the one that stands for it, so the service can list the group as the
library shows it (the per-member and per-id reads are in :mod:`src.db.repos.library_hidden`). A
workspace has no ``photo_state`` rows, so nothing is ever hidden there. Every statement runs inside
``project_tx``. An item member (item level) is hidden with its photo: ``item_state.photo_key`` to
``photo_state``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import ARRAY, bindparam, text
from sqlalchemy.dialects.postgresql import UUID


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class GroupVisibility:
    """The members of one group the library shows: how many, and the one that stands for it (the
    stored representative when it is shown, else the member closest to it)."""

    shown: int
    representative_key: int


_IMAGE_GROUPS_SQL = text(
    'SELECT g.lineage_id AS lineage, count(*)::int AS n, '
    '(array_agg(m.member_id ORDER BY m.is_representative DESC, m.cosine_to_rep DESC, m.member_id))[1] AS rep '
    'FROM near_dup_groups g JOIN near_dup_members m ON m.group_id = g.id '
    'LEFT JOIN photo_state ps ON ps.project_id = m.project_id AND ps.photo_key = m.member_id '
    'WHERE g.run_id = :run AND g.purpose = :purpose AND g.lineage_id = ANY(:lineages) '
    'AND NOT coalesce(ps.trashed_at IS NOT NULL OR ps.hidden, false) GROUP BY g.lineage_id'
).bindparams(bindparam('lineages', type_=ARRAY(UUID(as_uuid=True))))
_ITEM_GROUPS_SQL = text(
    'SELECT g.lineage_id AS lineage, count(*)::int AS n, '
    '(array_agg(m.member_id ORDER BY m.is_representative DESC, m.cosine_to_rep DESC, m.member_id))[1] AS rep '
    'FROM near_dup_groups g JOIN near_dup_members m ON m.group_id = g.id '
    'LEFT JOIN item_state s ON s.project_id = m.project_id AND s.item_key = m.member_id '
    'LEFT JOIN photo_state ps ON ps.project_id = s.project_id AND ps.photo_key = s.photo_key '
    'WHERE g.run_id = :run AND g.purpose = :purpose AND g.lineage_id = ANY(:lineages) '
    'AND NOT coalesce(ps.trashed_at IS NOT NULL OR ps.hidden, false) GROUP BY g.lineage_id'
).bindparams(bindparam('lineages', type_=ARRAY(UUID(as_uuid=True))))


async def group_visibility(
    session: AsyncSession,
    run_id: uuid.UUID,
    level: str,
    purpose: str,
    lineages: Sequence[uuid.UUID],
) -> dict[uuid.UUID, GroupVisibility]:
    """``lineage -> shown members`` for the groups of one run (by ``ix_near_dup_members_group``); a
    group with no shown member is absent."""
    if not lineages:
        return {}
    statement = _IMAGE_GROUPS_SQL if level == 'image' else _ITEM_GROUPS_SQL
    rows = await session.execute(
        statement, {'run': run_id, 'purpose': purpose, 'lineages': list(lineages)}
    )
    return {r.lineage: GroupVisibility(r.n, r.rep) for r in rows}
