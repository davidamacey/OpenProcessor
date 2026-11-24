"""What a library hides from the near-duplicate reads: its trashed and hidden photos.

A library lists those photos only on its own routes (the Trash and Hidden screens); the near-duplicate
routes are shared with a workspace and read members by key. These reads say which members, or which
wire ids, belong to a photo the library hides, so the service can leave them out. A workspace has no
``photo_state`` rows, so nothing is ever hidden there. Every statement runs inside ``project_tx``.

An item member (item level) is hidden with its photo: ``item_state.photo_key`` to ``photo_state``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import ARRAY, BigInteger, bindparam, text
from sqlalchemy.dialects.postgresql import UUID

from src.domain.wire_ids import to_uuid, to_wire


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable, Sequence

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


_IMAGE_HIDDEN_KEYS_SQL = text(
    'SELECT ps.photo_key AS key FROM photo_state ps '
    'WHERE ps.project_id = :project AND ps.photo_key = ANY(:keys) '
    'AND (ps.trashed_at IS NOT NULL OR ps.hidden)'
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))
_ITEM_HIDDEN_KEYS_SQL = text(
    'SELECT s.item_key AS key FROM item_state s '
    'JOIN photo_state ps ON ps.project_id = s.project_id AND ps.photo_key = s.photo_key '
    'WHERE s.project_id = :project AND s.item_key = ANY(:keys) '
    'AND (ps.trashed_at IS NOT NULL OR ps.hidden)'
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))


async def hidden_member_keys(
    session: AsyncSession, project_id: uuid.UUID, level: str, keys: Iterable[int]
) -> set[int]:
    """The member keys among ``keys`` whose photo the library hides (by ``photo_state``'s key and
    ``pk_item_state``)."""
    wanted = sorted(set(keys))
    if not wanted:
        return set()
    statement = _IMAGE_HIDDEN_KEYS_SQL if level == 'image' else _ITEM_HIDDEN_KEYS_SQL
    rows = await session.execute(statement, {'project': project_id, 'keys': wanted})
    return {r.key for r in rows}


_IMAGE_HIDDEN_IDS_SQL = text(
    'SELECT p.image_id AS wire FROM photos p '
    'JOIN photo_state ps ON ps.project_id = p.project_id AND ps.photo_key = p.photo_key '
    'WHERE p.project_id = :project AND p.image_id = ANY(:ids) '
    'AND (ps.trashed_at IS NOT NULL OR ps.hidden)'
).bindparams(bindparam('ids', type_=ARRAY(UUID(as_uuid=True))))
_ITEM_HIDDEN_IDS_SQL = text(
    'SELECT i.crop_id AS wire FROM items i '
    'JOIN item_state s ON s.project_id = i.project_id AND s.item_key = i.item_key '
    'JOIN photo_state ps ON ps.project_id = s.project_id AND ps.photo_key = s.photo_key '
    'WHERE i.project_id = :project AND i.crop_id = ANY(:ids) '
    'AND (ps.trashed_at IS NOT NULL OR ps.hidden)'
).bindparams(bindparam('ids', type_=ARRAY(UUID(as_uuid=True))))


async def hidden_wire_ids(
    session: AsyncSession, project_id: uuid.UUID, level: str, wire_ids: Iterable[str]
) -> set[str]:
    """The wire ids among ``wire_ids`` (image ids, or crop ids at the item level) whose photo the
    library hides."""
    wanted = sorted({to_uuid(w) for w in wire_ids})
    if not wanted:
        return set()
    statement = _IMAGE_HIDDEN_IDS_SQL if level == 'image' else _ITEM_HIDDEN_IDS_SQL
    rows = await session.execute(statement, {'project': project_id, 'ids': wanted})
    return {to_wire(r.wire) for r in rows}
