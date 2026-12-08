"""The region cluster cards' reads of the serving region-box partition (``GET /regions/clusters``).

Clusters hold boxes: a box partition is read by joining ``cluster_memberships`` (``subject_key`` is the
box's ``box_key``) to ``box_state`` and ``item_state``. The cards count the live good boxes of each
cluster; a card's ``size`` is the items with at least one such box, ``box_count`` the boxes. Excluded
holdout items never count. The representatives are the best-scored boxes of each cluster (a ``LATERAL``
per cluster on ``ix_cluster_memberships_cluster``).

:func:`box_clusters` is the same serving partition read the other way round: the cluster of each box of a
set (the export's strata). Every function takes a session already inside ``project_tx``. Statements are constants; every value is
bound.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from sqlalchemy import text

from src.db.queries.item_filter.cluster import SERVING_PARTITION


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


_SERVING = text(
    'SELECT a.serving_partition_id FROM cluster_activations a '
    "WHERE a.project_id = :p AND a.target = 'region_box' AND a.level = 'class' "
    'AND a.embedding_field = (SELECT sp.vector_field FROM embedding_spaces sp '
    "WHERE sp.project_id = :p AND sp.target = 'box' AND sp.role = 'primary')"
)

_FROM = (
    'FROM cluster_memberships m JOIN box_state b ON b.box_key = m.subject_key AND b.project_id = :p '
    'JOIN item_state s ON s.item_key = b.item_key'
)
_WHERE = (
    'WHERE m.partition_id = ANY(:parts) AND m.cluster_uid IS NOT NULL AND b.state = ANY(:states) '
    'AND NOT s.holdout AND (CAST(:max_rank AS int) IS NULL OR s.rank <= :max_rank)'
)
_CARDS = text(
    'SELECT m.cluster_uid, count(*) AS box_count, count(DISTINCT b.item_key) AS size, '
    'count(DISTINCT b.item_key) FILTER (WHERE s.class_validated) AS validated '
    f'{_FROM} {_WHERE} GROUP BY m.cluster_uid ORDER BY size DESC, m.cluster_uid LIMIT :n'
)  # nosec B608  constants
_TOPS = text(
    "SELECT m.cluster_uid, pc.name, coalesce(s.detector_class_name, '') AS det, "
    'count(DISTINCT b.item_key) AS n '
    f'{_FROM} LEFT JOIN project_classes pc ON pc.project_id = s.project_id AND pc.class_id = s.class_id '
    f'{_WHERE} AND m.cluster_uid = ANY(CAST(:uids AS uuid[])) GROUP BY m.cluster_uid, pc.name, 3'
)  # nosec B608  constants
_BOX_CLUSTERS = text(
    'SELECT m.subject_key, m.cluster_uid FROM cluster_memberships m '
    'WHERE m.partition_id = ANY(CAST(:parts AS uuid[])) AND m.subject_key = ANY(CAST(:keys AS bigint[])) '
    'AND m.cluster_uid IS NOT NULL'
)
_ITEM_CLUSTERS = text(
    'SELECT m.subject_key, m.cluster_uid FROM cluster_memberships m '
    f'WHERE m.partition_id = {SERVING_PARTITION} '  # nosec B608  constants
    'AND m.subject_key = ANY(CAST(:keys AS bigint[])) AND m.cluster_uid IS NOT NULL'
)
_REPRESENTATIVES = text(
    """SELECT u.cluster_uid, r.crop_id, r.box_id
FROM unnest(CAST(:uids AS uuid[])) WITH ORDINALITY AS u(cluster_uid, ord)
CROSS JOIN LATERAL (
  SELECT s.crop_id, b.box_id, m.score, m.subject_key
  FROM cluster_memberships m JOIN box_state b ON b.box_key = m.subject_key AND b.project_id = :p
    JOIN item_state s ON s.item_key = b.item_key
  WHERE m.partition_id = ANY(:parts) AND m.cluster_uid = u.cluster_uid AND b.state = ANY(:states)
    AND NOT s.holdout AND (CAST(:max_rank AS int) IS NULL OR s.rank <= :max_rank)
  ORDER BY m.score DESC NULLS LAST, m.subject_key DESC LIMIT :per) r
ORDER BY u.ord, r.score DESC NULLS LAST, r.subject_key DESC"""
)


@dataclass(frozen=True)
class RegionCard:
    cluster_uid: uuid.UUID
    size: int
    box_count: int
    validated: int
    top_class: str | None
    top_detector: str | None


@dataclass
class _Tally:
    classes: dict[str, int] = field(default_factory=dict)
    detectors: dict[str, int] = field(default_factory=dict)


def _top(counts: dict[str, int]) -> str | None:
    return min(counts, key=lambda k: (-counts[k], k)) if counts else None


async def serving_partitions(session: AsyncSession, project_id: uuid.UUID) -> list[uuid.UUID]:
    """The region-box partitions the project serves (none: no region clustering run is served)."""
    return [row[0] for row in await session.execute(_SERVING, {'p': project_id})]


async def box_clusters(
    session: AsyncSession, parts: Sequence[uuid.UUID], box_keys: Sequence[int]
) -> dict[int, uuid.UUID]:
    """The serving cluster of each box in ``box_keys`` (one statement, by ``pk_cluster_memberships``);
    a box with no placement in ``parts`` or an unassigned one is absent."""
    if not parts or not box_keys:
        return {}
    rows = await session.execute(_BOX_CLUSTERS, {'parts': list(parts), 'keys': list(box_keys)})
    return {int(key): uid for key, uid in rows}


async def item_clusters(
    session: AsyncSession, project_id: uuid.UUID, item_keys: Sequence[int]
) -> dict[int, uuid.UUID]:
    """The serving item-partition cluster of each item in ``item_keys`` (one statement, by
    ``pk_cluster_memberships``); an item with no placement, an unassigned one, or a project that
    serves no item partition is absent."""
    if not item_keys:
        return {}
    rows = await session.execute(
        _ITEM_CLUSTERS, {'flt_project': project_id, 'keys': list(item_keys)}
    )
    return {int(key): uid for key, uid in rows}


async def region_cards(
    session: AsyncSession,
    project_id: uuid.UUID,
    parts: Sequence[uuid.UUID],
    *,
    states: Sequence[str],
    max_rank: int | None,
    max_clusters: int,
) -> list[RegionCard]:
    """The ``max_clusters`` largest clusters of the partitions, with each one's most common class and
    detector class among its items (two statements)."""
    if not parts:
        return []
    base = {'p': project_id, 'parts': list(parts), 'states': list(states), 'max_rank': max_rank}
    rows = (await session.execute(_CARDS, {**base, 'n': max_clusters})).all()
    if not rows:
        return []
    tops: dict[uuid.UUID, _Tally] = {}
    uids = [str(r[0]) for r in rows]
    for uid, class_name, det, n in await session.execute(_TOPS, {**base, 'uids': uids}):
        tally = tops.setdefault(uid, _Tally())
        if class_name:
            tally.classes[class_name] = tally.classes.get(class_name, 0) + int(n)
        if det:
            tally.detectors[det] = tally.detectors.get(det, 0) + int(n)
    return [
        RegionCard(
            uid,
            int(size),
            int(box_count),
            int(validated),
            _top(tops.get(uid, _Tally()).classes),
            _top(tops.get(uid, _Tally()).detectors),
        )
        for uid, box_count, size, validated in rows
    ]


async def region_representatives(
    session: AsyncSession,
    project_id: uuid.UUID,
    parts: Sequence[uuid.UUID],
    cluster_uids: Sequence[uuid.UUID],
    *,
    states: Sequence[str],
    max_rank: int | None,
    per_cluster: int,
) -> dict[uuid.UUID, list[tuple[uuid.UUID, str]]]:
    """The ``per_cluster`` best-scored ``(crop id, box id)`` of each cluster, best first; a box with
    no score sorts after every scored one."""
    if not parts or not cluster_uids or per_cluster <= 0:
        return {}
    rows = await session.execute(
        _REPRESENTATIVES,
        {
            'p': project_id,
            'parts': list(parts),
            'uids': [str(u) for u in cluster_uids],
            'states': list(states),
            'max_rank': max_rank,
            'per': per_cluster,
        },
    )
    found: dict[uuid.UUID, list[tuple[uuid.UUID, str]]] = {}
    for uid, crop_id, box_id in rows:
        found.setdefault(uid, []).append((crop_id, box_id))
    return found
