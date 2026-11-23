"""The reads behind ``/clusters`` on the ``core`` library: the serving clustering run of the item
space and the items it placed. Every function takes a session inside ``project_tx`` and names the
index it uses (planned by ``tests/db/test_core_people_plans.py``):

- the serving run: ``uq_cluster_activations_served_key``, then ``cluster_partitions`` by primary key.
  A run is served only when its ``embedding_field`` is the field of the primary item space, so a run
  made in the space of the other encoder is never read;
- clusters of a category: ``cluster_memberships`` by ``(partition_id, subject_key)``, each item by
  ``pk_item_state``, grouped on ``display_no`` (``uq_partition_clusters_display_no``);
- the members of one cluster: ``ix_cluster_memberships_cluster`` in its own order
  (``score DESC NULLS LAST, subject_key DESC``), which is the keyset order of the page.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import ARRAY, BigInteger, bindparam, text


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

_CLASSES = bindparam('ids', type_=ARRAY(BigInteger()))
_SERVING = text(
    'SELECT p.id, p.n_clusters, p.finished_at, p.created_at FROM cluster_activations a '
    'JOIN cluster_partitions p ON p.id = a.serving_partition_id '
    "WHERE a.project_id = :p AND a.target = 'item' AND a.level = 'class' "
    'AND a.embedding_field = :field'
)
_COUNTS = text(
    'SELECT pc.display_no, count(*) AS n FROM cluster_memberships m '
    'JOIN item_state s ON s.item_key = m.subject_key '
    'LEFT JOIN partition_clusters pc ON pc.partition_id = m.partition_id '
    'AND pc.cluster_uid = m.cluster_uid '
    'WHERE m.partition_id = :part AND s.class_id = ANY(:ids) AND NOT s.excluded '
    'GROUP BY pc.display_no ORDER BY n DESC, pc.display_no LIMIT :cap'
).bindparams(_CLASSES)
_CLUSTER = text(
    'SELECT cluster_uid FROM partition_clusters WHERE partition_id = :part AND display_no = :no'
)
_VISIBLE = (
    'EXISTS (SELECT 1 FROM photo_state ps WHERE ps.photo_key = s.photo_key '
    'AND ps.trashed_at IS NULL AND NOT ps.hidden)'
)
_MEMBERS_HEAD = (
    'SELECT m.subject_key AS item_key, m.score, s.photo_key, s.detector_confidence, '  # nosec B608  constants
    'pc.name AS class_name FROM cluster_memberships m '
    'JOIN item_state s ON s.item_key = m.subject_key '
    'LEFT JOIN project_classes pc ON pc.project_id = s.project_id AND pc.class_id = s.class_id '
    'WHERE m.partition_id = :part AND m.cluster_uid = :uid AND s.class_id = ANY(:ids) '
    f'AND NOT s.excluded AND {_VISIBLE} '
)
_MEMBERS_ORDER = 'ORDER BY m.score DESC NULLS LAST, m.subject_key DESC LIMIT :limit'
_AFTER_SCORED = (
    'AND (m.score < :after_score OR (m.score = :after_score AND m.subject_key < :after_key) '
    'OR m.score IS NULL) '
)
_AFTER_UNSCORED = 'AND m.score IS NULL AND m.subject_key < :after_key '
_MEMBERS_FIRST = text(_MEMBERS_HEAD + _MEMBERS_ORDER).bindparams(_CLASSES)
_MEMBERS_AFTER_SCORED = text(_MEMBERS_HEAD + _AFTER_SCORED + _MEMBERS_ORDER).bindparams(_CLASSES)
_MEMBERS_AFTER_UNSCORED = text(_MEMBERS_HEAD + _AFTER_UNSCORED + _MEMBERS_ORDER).bindparams(
    _CLASSES
)


@dataclass(frozen=True)
class ServingRun:
    partition_id: uuid.UUID
    n_clusters: int
    finished_at: dt.datetime | None
    created_at: dt.datetime


@dataclass(frozen=True)
class MemberRow:
    item_key: int
    score: float | None
    photo_key: int
    detector_confidence: float | None
    class_name: str | None


#: ``(score, item_key)`` of the last member of a page; ``score`` is ``None`` for an unscored one.
MemberCursor = tuple[float | None, int]


async def serving_run(session: AsyncSession, project: uuid.UUID, field: str) -> ServingRun | None:
    """The run the project serves for the item space whose vector field is ``field``."""
    row = (await session.execute(_SERVING, {'p': project, 'field': field})).first()
    if row is None:
        return None
    return ServingRun(row.id, int(row.n_clusters or 0), row.finished_at, row.created_at)


async def category_counts(
    session: AsyncSession, partition: uuid.UUID, class_ids: Sequence[int], cap: int
) -> dict[int | None, int]:
    """Items of these classes per ``display_no`` of the run, largest first, at most ``cap`` groups;
    the ``None`` key holds the items the run left without a cluster."""
    rows = await session.execute(_COUNTS, {'part': partition, 'ids': list(class_ids), 'cap': cap})
    return {None if r.display_no is None else int(r.display_no): int(r.n) for r in rows}


async def cluster_uid_of(
    session: AsyncSession, partition: uuid.UUID, display_no: int
) -> uuid.UUID | None:
    """The cluster of the run with this display number (``uq_partition_clusters_display_no``)."""
    row = (await session.execute(_CLUSTER, {'part': partition, 'no': display_no})).first()
    return None if row is None else row.cluster_uid


async def members_after(
    session: AsyncSession,
    partition: uuid.UUID,
    cluster_uid: uuid.UUID,
    class_ids: Sequence[int],
    after: MemberCursor | None,
    limit: int,
) -> list[MemberRow]:
    """The next ``limit`` visible items of the cluster after ``after``, best score first."""
    params: dict[str, object] = {
        'part': partition,
        'uid': cluster_uid,
        'ids': list(class_ids),
        'limit': limit,
    }
    statement = _MEMBERS_FIRST
    if after is not None:
        score, key = after
        params['after_key'] = key
        if score is None:
            statement = _MEMBERS_AFTER_UNSCORED
        else:
            params['after_score'] = score
            statement = _MEMBERS_AFTER_SCORED
    rows = await session.execute(statement, params)
    return [
        MemberRow(
            int(r.item_key),
            None if r.score is None else float(r.score),
            int(r.photo_key),
            None if r.detector_confidence is None else float(r.detector_confidence),
            r.class_name,
        )
        for r in rows
    ]
