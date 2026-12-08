"""The auto-label loop's reads of the partition it pinned (15b row 77).

A root is one cluster of a partition; its members are the ``assigned`` rows of ``cluster_memberships``
(a ``review`` member never propagates). Everything here is by partition id, never by the project's
current serving partition, so a run that pinned a partition keeps reading it after the project serves
another. Every function takes a session already inside ``project_tx``; statements are constants or built
from constants and every value is bound.

* :func:`partition_roots`: the clusters of the partition with their display numbers
  (``partition_clusters`` by its primary key).
* :func:`survey_roots`: members and eligible members per cluster, one ``GROUP BY cluster_uid`` over the
  partition's assigned members (``ix_cluster_memberships_cluster``), keyset on ``cluster_uid``; the
  eligible ones are :func:`~src.db.repos.vlm_work.eligible_sql`'s, the one rule of what a machine may
  be asked about and write.
* :func:`root_members`: one cluster's members with the lock state the loop needs (the same index, the
  state row by its key, the class name from the registry).
* :func:`member_roots`: the cluster of each item among given item keys (``pk_cluster_memberships``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import text

from src.db.repos.selection_reads import CLASS_LOCKED
from src.db.repos.vlm_work import eligible_sql
from src.domain.ingest_class_sources import LABEL_IMPORT_CLASS_SOURCE
from src.domain.wire_ids import to_wire


if TYPE_CHECKING:
    import uuid
    from collections.abc import Collection, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

ASSIGNED: Final = 'assigned'
SURVEY_PAGE: Final = 500
"""Clusters per statement of the survey; the next page starts after the last ``cluster_uid``."""

_ROOTS = text(
    'SELECT cluster_uid, size, display_no FROM partition_clusters WHERE partition_id = :p '
    'ORDER BY display_no'
)
_SURVEY = (
    'SELECT m.cluster_uid, count(*) AS members, '  # nosec B608  constants
    f'count(*) FILTER (WHERE {eligible_sql()}) AS eligible '
    'FROM cluster_memberships m JOIN item_state s ON s.item_key = m.subject_key '
    f"WHERE m.partition_id = :part AND m.state = '{ASSIGNED}' AND s.project_id = :flt_project "
    'AND m.cluster_uid > CAST(:after AS uuid) {named} '
    'GROUP BY m.cluster_uid ORDER BY m.cluster_uid LIMIT :lim'
)
_NAMED = 'AND m.cluster_uid = ANY(CAST(:uids AS uuid[]))'
_MEMBERS = text(
    'SELECT s.crop_id, s.holdout, s.excluded, s.class_validated, '  # nosec B608  constants
    f'{CLASS_LOCKED} AS class_locked, pc.name AS class_name '
    'FROM cluster_memberships m JOIN item_state s ON s.item_key = m.subject_key '
    'LEFT JOIN project_classes pc ON pc.project_id = s.project_id AND pc.class_id = s.class_id '
    f"WHERE m.partition_id = :part AND m.cluster_uid = :uid AND m.state = '{ASSIGNED}' "
    'AND s.project_id = :flt_project ORDER BY s.crop_id'
)
_MEMBER_ROOTS = text(
    'SELECT m.subject_key, m.cluster_uid FROM cluster_memberships m '  # nosec B608  constants
    f"WHERE m.partition_id = :part AND m.subject_key = ANY(:keys) AND m.state = '{ASSIGNED}'"
)


@dataclass(frozen=True)
class RootRow:
    cluster_uid: uuid.UUID
    size: int
    display_no: int


@dataclass(frozen=True)
class RootCount:
    cluster_uid: uuid.UUID
    members: int
    eligible: int


@dataclass(frozen=True)
class MemberRow:
    """One member of a cluster as the lock rule sees it: ``class_locked`` is the class half of the item
    lock (a person's class, a validated import's class, the holdout); ``class_validated`` is any
    writer's validation."""

    crop_id: str
    holdout: bool
    excluded: bool
    class_validated: bool
    class_locked: bool
    class_name: str | None


async def partition_roots(session: AsyncSession, partition_id: uuid.UUID) -> list[RootRow]:
    """The clusters of ``partition_id`` in display order."""
    rows = await session.execute(_ROOTS, {'p': partition_id})
    return [RootRow(uid, int(size), int(display_no)) for uid, size, display_no in rows]


async def survey_roots(
    session: AsyncSession,
    project_id: uuid.UUID,
    partition_id: uuid.UUID,
    *,
    cluster_uids: Collection[uuid.UUID] | None,
) -> list[RootCount]:
    """Members and eligible members of each cluster of the partition that has a member (only the
    named ones with ``cluster_uids``), in ``cluster_uid`` order, read a page at a time."""
    sql = _SURVEY.format(named='' if cluster_uids is None else _NAMED)
    found: list[RootCount] = []
    after = '00000000-0000-0000-0000-000000000000'
    while True:
        params: dict[str, Any] = {
            'part': partition_id,
            'flt_project': project_id,
            'sel_import': LABEL_IMPORT_CLASS_SOURCE,
            'after': after,
            'lim': SURVEY_PAGE,
        }
        if cluster_uids is not None:
            params['uids'] = [str(u) for u in cluster_uids]
        page = [
            RootCount(uid, int(members), int(eligible))
            for uid, members, eligible in await session.execute(text(sql), params)  # nosec B608  constants
        ]
        found.extend(page)
        if len(page) < SURVEY_PAGE:
            return found
        after = str(page[-1].cluster_uid)


async def root_members(
    session: AsyncSession, project_id: uuid.UUID, partition_id: uuid.UUID, cluster_uid: uuid.UUID
) -> list[MemberRow]:
    """The assigned members of one cluster, in crop id order."""
    rows = await session.execute(
        _MEMBERS,
        {
            'part': partition_id,
            'uid': cluster_uid,
            'flt_project': project_id,
            'sel_import': LABEL_IMPORT_CLASS_SOURCE,
        },
    )
    return [
        MemberRow(
            to_wire(r.crop_id),
            bool(r.holdout),
            bool(r.excluded),
            bool(r.class_validated),
            bool(r.class_locked),
            r.class_name,
        )
        for r in rows
    ]


async def member_roots(
    session: AsyncSession, partition_id: uuid.UUID, item_keys: Sequence[int]
) -> dict[int, uuid.UUID]:
    """The cluster each of ``item_keys`` is an assigned member of in the partition; an item with no
    placement, a ``review`` one or an unassigned one is absent."""
    if not item_keys:
        return {}
    rows = await session.execute(_MEMBER_ROOTS, {'part': partition_id, 'keys': list(item_keys)})
    return {int(key): uid for key, uid in rows}


__all__ = [
    'ASSIGNED',
    'SURVEY_PAGE',
    'MemberRow',
    'RootCount',
    'RootRow',
    'member_roots',
    'partition_roots',
    'root_members',
    'survey_roots',
]
