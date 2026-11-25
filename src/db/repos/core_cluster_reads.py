"""The reads behind ``/clusters`` on the ``core`` library: the serving clustering run of the item
space and the items it placed. Every function takes a session inside ``project_tx`` and names the
index it uses (planned by ``tests/db/test_core_people_plans.py``):

- the serving run: ``uq_cluster_activations_served_key``, then ``cluster_partitions`` by primary key.
  A run is served only when its ``embedding_field`` is the field of the primary item space, so a run
  made in the space of the other encoder is never read;
- the size of each cluster for a category: the kept summary ``sum_cluster_class_now`` (a base row per
  ``(partition, cluster, detector class, class)`` plus the deltas not yet compacted) read by its key
  prefix ``partition_id`` and ``ix_sum_deltas_cluster``, never the memberships of the run. It counts the
  live members: not excluded and not held out (the definition of every cluster card). The items of the
  category are read from ``sum_items_now`` the same way (``pk_sum_items``). A run whose summaries are
  still being written is ``ServingRun.filling`` and has no counts yet. While an exclusion rule hides
  photos, both are the summary less the live items on the hidden photos (``ViewFilter.left_out``:
  ``ix_item_state_photo_rank``, then ``pk_cluster_memberships``), a cost that follows those photos;
- the members of one cluster: ``ix_cluster_memberships_cluster`` in its own order
  (``score DESC NULLS LAST, subject_key DESC``), which is the keyset order of the page; the scored
  members and the unscored tail are read by statements of their own, each an index range with a limit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import ARRAY, BigInteger, bindparam, text


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession
    from sqlalchemy.sql.elements import TextClause

_CLASSES = bindparam('ids', type_=ARRAY(BigInteger()))
_SERVING = text(
    'SELECT p.id, p.n_clusters, p.finished_at, p.created_at, '
    'COALESCE(a.pending_partition_id = a.serving_partition_id, false) AS filling '
    'FROM cluster_activations a '
    'JOIN cluster_partitions p ON p.id = a.serving_partition_id '
    "WHERE a.project_id = :p AND a.target = 'item' AND a.level = 'class' "
    'AND a.embedding_field = :field'
)
_COUNTS = text(
    'SELECT pc.display_no, sum(k.n)::bigint AS n FROM sum_cluster_class_now k '
    'JOIN partition_clusters pc ON pc.partition_id = k.partition_id AND pc.cluster_uid = k.cluster_uid '
    'WHERE k.partition_id = :part AND k.class_id = ANY(:ids) '
    'GROUP BY pc.display_no HAVING sum(k.n) > 0 ORDER BY n DESC, pc.display_no LIMIT :cap'
).bindparams(_CLASSES)
_CATEGORY_ITEMS = text(
    'SELECT coalesce(sum(n), 0)::bigint FROM sum_items_now WHERE project_id = :p '
    'AND class_id = ANY(:ids) AND NOT excluded AND NOT holdout'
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
# ``m.score <= :after_score`` is the index bound that starts a deeper page at the cursor (the OR of the
# keyset alone is not an index condition); the unscored tail is a statement of its own, so neither
# one reads past its page nor sorts what it read.
# The cursor score is cast to ``real``, the column's own type: psycopg hands a ``real`` back as the
# shortest decimal (0.9), which as a ``float8`` is above the stored value and would repeat the page.
_AFTER_SCORED = (
    'AND m.score IS NOT NULL AND m.score <= CAST(:after_score AS real) '
    'AND (m.score < CAST(:after_score AS real) OR m.subject_key < :after_key) '
)
_UNSCORED = 'AND m.score IS NULL '
_AFTER_UNSCORED = _UNSCORED + 'AND m.subject_key < :after_key '
_MEMBERS_FIRST = text(_MEMBERS_HEAD + _MEMBERS_ORDER).bindparams(_CLASSES)
_MEMBERS_AFTER_SCORED = text(_MEMBERS_HEAD + _AFTER_SCORED + _MEMBERS_ORDER).bindparams(_CLASSES)
_MEMBERS_UNSCORED = text(_MEMBERS_HEAD + _UNSCORED + _MEMBERS_ORDER).bindparams(_CLASSES)
_MEMBERS_AFTER_UNSCORED = text(_MEMBERS_HEAD + _AFTER_UNSCORED + _MEMBERS_ORDER).bindparams(
    _CLASSES
)


@dataclass(frozen=True)
class ServingRun:
    partition_id: uuid.UUID
    n_clusters: int
    finished_at: dt.datetime | None
    created_at: dt.datetime
    filling: bool
    """The run's summaries are still being written (its first activation is serving and pending at
    once): its counts are unknown, never partial."""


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
    return ServingRun(
        row.id, int(row.n_clusters or 0), row.finished_at, row.created_at, bool(row.filling)
    )


_LIVE = 'NOT s.excluded AND NOT s.holdout'


def _hidden_items(left_out: str) -> TextClause:
    """The live items of the classes on the photos ``left_out`` holds (``ViewFilter.left_out``), each
    photo's items read by ``ix_item_state_photo_rank``."""
    return text(
        f'{_materialised(left_out)}SELECT count(*) FROM left_out o '  # nosec B608  constant fragments; values are bound
        'JOIN item_state s ON s.photo_key = o.photo_key '
        f'WHERE s.project_id = :p AND s.class_id = ANY(:ids) AND {_LIVE}'
    ).bindparams(_CLASSES)


def _materialised(left_out: str) -> str:
    """The hidden photos read first, so the planner starts from them and never from the run's
    clusters (PostgreSQL 18, 7.8.3 "Common Table Expression Materialization")."""
    return f'WITH left_out AS MATERIALIZED ({left_out}) '  # nosec B608  constant fragments; values are bound


def _hidden_counts(left_out: str) -> TextClause:
    """Per ``display_no`` of the run, the live items of the classes on the hidden photos: each item
    probes ``pk_cluster_memberships`` (``partition_id, subject_key``), then its cluster by
    ``partition_clusters``' primary key."""
    return text(
        f'{_materialised(left_out)}SELECT pc.display_no, count(*)::bigint AS n '  # nosec B608  constant fragments; values are bound
        'FROM left_out o JOIN item_state s ON s.photo_key = o.photo_key '
        'JOIN cluster_memberships m ON m.partition_id = :part AND m.subject_key = s.item_key '
        'JOIN partition_clusters pc ON pc.partition_id = m.partition_id '
        'AND pc.cluster_uid = m.cluster_uid '
        f'WHERE s.class_id = ANY(:ids) AND {_LIVE} GROUP BY pc.display_no'
    ).bindparams(_CLASSES)


async def category_counts(
    session: AsyncSession,
    partition: uuid.UUID,
    class_ids: Sequence[int],
    cap: int,
    left_out: str = '',
    view_params: Mapping[str, Any] | None = None,
) -> dict[int, int]:
    """Live items of these classes per ``display_no`` of the run, largest first, at most ``cap``
    clusters; read from the kept summary, so the cost is the run's clusters, not its members.
    While ``left_out`` holds the photos an exclusion view hides (``ViewFilter.left_out``, its values
    in ``view_params``), every cluster's summary (``LIMIT NULL`` is no limit: PostgreSQL 18, SELECT,
    "LIMIT Clause") less the live items on those photos, then the order and the cap."""
    params = {'part': partition, 'ids': list(class_ids), 'cap': cap if not left_out else None}
    rows = await session.execute(_COUNTS, params)
    counts = {int(r.display_no): int(r.n) for r in rows}
    if not left_out:
        return counts
    gone = await session.execute(_hidden_counts(left_out), {**(view_params or {}), **params})
    for r in gone:
        counts[int(r.display_no)] = counts.get(int(r.display_no), 0) - int(r.n)
    kept = sorted(((no, n) for no, n in counts.items() if n > 0), key=lambda c: (-c[1], c[0]))
    return dict(kept[:cap])


async def category_items(
    session: AsyncSession,
    project: uuid.UUID,
    class_ids: Sequence[int],
    left_out: str = '',
    view_params: Mapping[str, Any] | None = None,
) -> int:
    """Live items of these classes in the project (the base ``unplaced`` is measured against), from
    the kept summary; while ``left_out`` holds the photos an exclusion view hides, less the live
    items on them."""
    params = {'p': project, 'ids': list(class_ids)}
    row = (await session.execute(_CATEGORY_ITEMS, params)).first()
    items = 0 if row is None else int(row[0])
    if not left_out:
        return items
    gone = await session.execute(_hidden_items(left_out), {**(view_params or {}), **params})
    return items - int(gone.scalar_one())


async def cluster_uid_of(
    session: AsyncSession, partition: uuid.UUID, display_no: int
) -> uuid.UUID | None:
    """The cluster of the run with this display number (``uq_partition_clusters_display_no``)."""
    row = (await session.execute(_CLUSTER, {'part': partition, 'no': display_no})).first()
    return None if row is None else row.cluster_uid


async def _members(
    session: AsyncSession, statement: TextClause, params: dict[str, object], limit: int
) -> list[MemberRow]:
    rows = await session.execute(statement, {**params, 'limit': limit})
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


async def members_after(
    session: AsyncSession,
    partition: uuid.UUID,
    cluster_uid: uuid.UUID,
    class_ids: Sequence[int],
    after: MemberCursor | None,
    limit: int,
) -> list[MemberRow]:
    """The next ``limit`` visible items of the cluster after ``after``, best score first, the
    unscored last. A page that runs out of scored members continues in the unscored ones."""
    params: dict[str, object] = {'part': partition, 'uid': cluster_uid, 'ids': list(class_ids)}
    if after is None:
        return await _members(session, _MEMBERS_FIRST, params, limit)
    score, key = after
    if score is None:
        return await _members(session, _MEMBERS_AFTER_UNSCORED, {**params, 'after_key': key}, limit)
    scored = await _members(
        session, _MEMBERS_AFTER_SCORED, {**params, 'after_score': score, 'after_key': key}, limit
    )
    if len(scored) == limit:
        return scored
    return scored + await _members(session, _MEMBERS_UNSCORED, params, limit - len(scored))
