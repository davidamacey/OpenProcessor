"""The compactor, the rebuild of the tallies and the wait for in-flight writers (15b sections 6.5 to 6.7).

Writers only insert delta rows into ``sum_deltas``. :func:`compact_batch` moves a batch of them into the
base rows in one statement: ``DELETE ... RETURNING`` feeding one ``INSERT ... ON CONFLICT`` per base
table, the documented way to move rows (PostgreSQL 18, WITH queries, data-modifying statements).
``FOR UPDATE SKIP LOCKED`` gives a second compactor (a lapsed lease) another batch, and every upsert
orders its rows by the group keys so two compactors lock base rows in one order. A crash mid-batch rolls
the one transaction back: the deltas stay, readers sum base rows and pending deltas through the ``_now``
views and stay exact. This module is the only writer of a base summary table.

:func:`rebuild_tallies` recounts every key from the state tables and inserts the difference to what the
``_now`` views record as correcting deltas. Every kind runs inside ONE transaction at ``REPEATABLE READ``
("only sees data committed before the transaction began", transaction isolation page), so the tallies of
different kinds come from one instant and agree with the delta log; a writer's state change and its delta
commit together and compaction moves counts atomically, so the difference is exact without a lock. No
lock is taken.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import UUID

from src.db.repos import sum_cluster_sql as cluster_sql
from src.db.repos.upserts import fill_template
from src.db.session import project_tx
from src.domain import review_tabs, tallies
from src.domain.library_visibility import VISIBILITY_SQL


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

BATCH: Final = 10_000
"""Deltas one compactor transaction moves (round 3, M3: transaction p50 / p99 43 / 67 ms at 30 writers)."""
WAIT_POLL_S: Final = 0.2


@dataclass(frozen=True)
class SumKind:
    """One summary: its base table, key columns, the ``_now`` view and the SQL that counts it."""

    kind: int
    table: str
    view: str
    keys: tuple[str, ...]
    measures: tuple[str, ...]
    """The view's measure columns, in the order of ``truth``'s ``v0``, ``v1``..."""
    truth: str
    """A ``SELECT`` of the key columns and ``v0``.. from the state tables of project ``:p``."""
    conflict: tuple[str, ...]
    """The base table's primary key: ``project_id`` and the keys, or ``photo_key`` alone."""
    recorded_where: str = ''
    """An extra ``AND`` condition on the view's rows when they are compared with ``truth``."""


# the no-class key is ``tallies.NO_CLASS`` (-1); tests/storage/test_tallies_offline.py holds the two together
_REVIEW_BRANCH = (
    "SELECT '@TAB@' AS tab, coalesce(s.class_id, -1) AS class_id, s.holdout AS holdout, 1 AS v0 "
    'FROM item_state s WHERE s.project_id = :p AND @PREDICATE@'
)


def _review_truth() -> str:
    branches = [
        _REVIEW_BRANCH.replace('@TAB@', tab).replace('@PREDICATE@', review_tabs.sql_predicate(tab))
        for tab in review_tabs.TALLIED_TABS
    ]
    return '\nUNION ALL\n'.join(branches)


_ITEM_COUNT = 'NOT s.excluded AND NOT s.holdout'
SPECS: tuple[SumKind, ...] = (
    SumKind(
        tallies.KIND_ITEMS, 'sum_items', 'sum_items_now',
        ('source', 'class_id', 'class_source', 'label_source', 'class_validated', 'excluded', 'holdout'),
        ('n',),
        """SELECT p.source, coalesce(s.class_id, -1) AS class_id,
               coalesce(s.class_source, '') AS class_source, coalesce(s.label_source, '') AS label_source,
               s.class_validated, s.excluded, s.holdout, 1 AS v0
            FROM item_state s JOIN photos p ON p.photo_key = s.photo_key AND p.project_id = :p
            WHERE s.project_id = :p""",
        ('project_id', 'source', 'class_id', 'class_source', 'label_source', 'class_validated',
         'excluded', 'holdout'),
    ),
    SumKind(
        tallies.KIND_REVIEW, 'sum_review', 'sum_review_now', ('tab', 'class_id', 'holdout'), ('n',),
        _review_truth(), ('project_id', 'tab', 'class_id', 'holdout'),
    ),
    SumKind(
        tallies.KIND_REGION, 'sum_region', 'sum_region_now',
        ('class_id', 'region_status', 'region_validated', 'region_verifier'), ('n',),
        """SELECT coalesce(s.class_id, -1) AS class_id,
               coalesce(s.region_status, '') AS region_status, s.region_validated,
               coalesce(s.region_verifier, '') AS region_verifier, 1 AS v0
            FROM item_state s WHERE s.project_id = :p""",
        ('project_id', 'class_id', 'region_status', 'region_validated', 'region_verifier'),
    ),
    SumKind(
        tallies.KIND_BOX, 'sum_box', 'sum_box_now', ('detector', 'state'), ('n',),
        """SELECT coalesce(b.detector, '') AS detector, b.state, 1 AS v0
           FROM box_state b WHERE b.project_id = :p""",
        ('project_id', 'detector', 'state'),
    ),
    SumKind(
        tallies.KIND_PHOTOS, 'sum_photos', 'sum_photos_now', ('source', 'located'), ('n',),
        """SELECT p.source, c.lat IS NOT NULL AS located, 1 AS v0
           FROM photos p LEFT JOIN photo_capture c ON c.photo_key = p.photo_key AND c.project_id = :p
           WHERE p.project_id = :p""",
        ('project_id', 'source', 'located'),
    ),
    SumKind(
        tallies.KIND_PHOTO_COUNTS, 'photo_counts', 'photo_counts_now', ('photo_key',),
        ('n', 'labeled', 'validated', 'unlabeled', 'in_holdout'),
        fill_template(
            """SELECT p.photo_key,
               count(*) FILTER (WHERE @COUNTED@) AS v0,
               count(*) FILTER (WHERE @COUNTED@ AND s.class_id IS NOT NULL) AS v1,
               count(*) FILTER (WHERE @COUNTED@ AND s.class_validated) AS v2,
               count(*) FILTER (WHERE @COUNTED@ AND s.class_id IS NULL) AS v3,
               count(*) FILTER (WHERE NOT s.excluded AND s.holdout) AS v4
            FROM photos p LEFT JOIN item_state s ON s.photo_key = p.photo_key AND s.project_id = :p
            WHERE p.project_id = :p GROUP BY p.photo_key""",
            COUNTED=_ITEM_COUNT,
        ),
        ('photo_key',),
        # an erased photo takes its base row with it (cascade) but leaves the pending deltas of writers
        # that ran before the erasure; no reader asks for them and the compactor drops them, so they
        # are not drift
        'AND EXISTS (SELECT 1 FROM photos ph WHERE ph.photo_key = photo_counts_now.photo_key)',
    ),
    SumKind(
        tallies.KIND_TIMELINE, 'sum_timeline', 'sum_timeline_now', ('bucket', 'vis'), ('n',),
        fill_template(
            'SELECT @BUCKET@ AS bucket, @VISIBILITY@ AS vis, 1 AS v0 '
            'FROM photo_state WHERE project_id = :p',
            BUCKET=tallies.BUCKET_SQL,
            VISIBILITY=VISIBILITY_SQL,
        ),
        ('project_id', 'bucket', 'vis'),
    ),
)  # fmt: skip
_BY_KIND = {spec.kind: spec for spec in SPECS}


def _upsert(spec: SumKind) -> str:
    """The ``kN`` sub-statement of the compactor: one base table, rows ordered by the group keys."""
    if spec.kind == tallies.KIND_PHOTO_COUNTS:
        # A photo erased since the delta was written has no row to count in (the foreign key). A bare
        # EXISTS reads the statement's snapshot, so an erasure that commits after it still fails the
        # insert's foreign key check. ``FOR KEY SHARE`` (the lock that check takes; PostgreSQL 18,
        # SELECT, the locking clause) waits for an erasure in flight and, in READ COMMITTED, skips the
        # row it deleted; the lock then holds the photo until this transaction ends. It cannot sit in
        # the grouped SELECT (no locking clause with GROUP BY), so it is a CTE of its own, and
        # MATERIALIZED so the planner keeps it. Key order, as the erasure takes its photo locks.
        return """live AS MATERIALIZED (
  SELECT photo_key FROM photos
  WHERE photo_key IN (SELECT photo_key FROM moved WHERE kind = 6)
  ORDER BY photo_key FOR KEY SHARE OF photos),
k6 AS (
  INSERT INTO photo_counts AS s (photo_key, project_id, items, labeled, validated, unlabeled, in_holdout)
  SELECT m.photo_key, m.project_id, sum(m.n)::integer, sum(m.m[1])::integer, sum(m.m[2])::integer,
         sum(m.m[3])::integer, sum(m.m[4])::integer
  FROM moved m WHERE m.kind = 6
    AND m.photo_key IN (SELECT photo_key FROM live)
  GROUP BY m.photo_key, m.project_id ORDER BY m.photo_key
  ON CONFLICT (photo_key) DO UPDATE SET items = s.items + EXCLUDED.items,
    labeled = s.labeled + EXCLUDED.labeled, validated = s.validated + EXCLUDED.validated,
    unlabeled = s.unlabeled + EXCLUDED.unlabeled, in_holdout = s.in_holdout + EXCLUDED.in_holdout)"""
    group = ', '.join(f'm.{c}' for c in spec.conflict)
    cols = ', '.join(spec.conflict)
    return fill_template(
        """k@KIND@ AS (
  INSERT INTO @TABLE@ AS s (@COLS@, n)
  SELECT @GROUP@, sum(m.n) FROM moved m WHERE m.kind = @KIND@ GROUP BY @GROUP@ ORDER BY @GROUP@
  ON CONFLICT (@COLS@) DO UPDATE SET n = s.n + EXCLUDED.n)""",
        KIND=str(spec.kind),
        TABLE=spec.table,
        COLS=cols,
        GROUP=group,
    )


def compact_sql() -> str:
    """The one statement of a compactor batch (15b section 6.5). Returns ``n_moved`` and the
    ``(partition, cluster)`` pairs of the cluster kinds it moved (``NULL`` when it moved none)."""
    kinds = ',\n'.join([*(_upsert(spec) for spec in SPECS), *cluster_sql.UPSERTS])
    return f"""WITH batch AS (
  SELECT project_id, kind, delta_id FROM sum_deltas
  WHERE project_id = :p ORDER BY kind, delta_id LIMIT :batch FOR UPDATE SKIP LOCKED
), moved AS (
  DELETE FROM sum_deltas d USING batch b
  WHERE (d.project_id, d.kind, d.delta_id) = (b.project_id, b.kind, b.delta_id)
  RETURNING d.*
), {kinds}, {cluster_sql.TOUCHED}
SELECT (SELECT count(*) FROM moved) AS n_moved{cluster_sql.TOUCHED_RESULT}"""  # nosec B608  constants, no input


def rebuild_sql(spec: SumKind) -> str:
    """Insert the difference between the true count of each key and what the ``_now`` view holds."""
    keys = ', '.join(spec.keys)
    cols = [f'v{i}' for i in range(len(spec.measures))]
    truth = ', '.join(f'{c} AS t{i}, 0 AS r{i}' for i, c in enumerate(cols))
    recorded = ', '.join(f'0, {m}' for m in spec.measures)
    sums = ', '.join(f'sum(t{i}) - sum(r{i}) AS d{i}' for i in range(len(cols)))
    differs = ' OR '.join(f'd{i} <> 0' for i in range(len(cols)))
    m_columns = ', m' if len(cols) > 1 else ''
    m_values = (
        ', ARRAY[' + ', '.join(f'k.d{i}' for i in range(1, len(cols))) + ']'
        if len(cols) > 1
        else ''
    )
    return f"""INSERT INTO sum_deltas (project_id, kind, {keys}, n{m_columns})
SELECT :p, {spec.kind}, {', '.join(f'k.{c}' for c in spec.keys)}, k.d0{m_values}
FROM (
  SELECT {keys}, {sums}
  FROM (
    SELECT {keys}, {truth} FROM ({spec.truth}) tt
    UNION ALL
    SELECT {keys}, {recorded} FROM {spec.view} WHERE project_id = :p {spec.recorded_where}
  ) x GROUP BY {keys}
) k WHERE {differs}"""  # nosec B608  built from the constant SPECS, no input


_P = bindparam('p', type_=UUID(as_uuid=True))


async def compact_batch(session: AsyncSession, project: uuid.UUID, *, batch: int = BATCH) -> int:
    """Fold up to ``batch`` pending deltas of the project into the base rows; the rows moved.
    A batch that moved cluster kinds then rewrites the cards of the clusters it touched, as a
    second statement (sub-statements of one ``WITH`` cannot see each other's effects, so the
    roll-up reads the base rows the first statement wrote). The caller commits after each batch
    (one transaction per batch)."""
    result = await session.execute(
        text(compact_sql()).bindparams(_P), {'p': project, 'batch': batch}
    )
    moved, parts, clusters = result.one()
    if parts:
        pairs = {'parts': parts, 'clusters': clusters}
        await session.execute(text(cluster_sql.LOCK_CARDS), pairs)
        await session.execute(text(cluster_sql.batch_cards()), pairs)
    return int(moved)


async def has_pending(session: AsyncSession, project: uuid.UUID) -> bool:
    """Whether the project has a delta to compact: one probe of the key prefix ``(project_id, kind)``."""
    result = await session.execute(
        text('SELECT EXISTS (SELECT 1 FROM sum_deltas WHERE project_id = :p)').bindparams(_P),
        {'p': project},
    )
    return bool(result.scalar_one())


REBUILD_ISOLATION: Final = 'REPEATABLE READ'


async def rebuild_tallies(
    factory: async_sessionmaker[AsyncSession],
    project: uuid.UUID,
    *,
    kinds: Sequence[int] = tallies.KINDS,
) -> dict[int, int]:
    """Insert the correcting deltas of each kind in ``kinds``; the number of keys corrected per kind.

    Opens its own project transaction at ``REPEATABLE READ`` and commits it: the isolation level is
    set through ``Session.connection(execution_options=...)``, the only point at which SQLAlchemy lets
    one transaction choose it (the scope statement of ``project_tx`` would already have taken the
    snapshot, and ``SET TRANSACTION`` after a query is an error). It writes, so it is not read only.
    The compactor folds the deltas in with the next batch.
    """
    unknown = sorted(set(kinds) - set(_BY_KIND))
    if unknown:
        raise ValueError(f'no summary of kind {unknown}')
    corrected: dict[int, int] = {}
    async with factory() as session, project_tx(session, project):
        await session.connection(execution_options={'isolation_level': REBUILD_ISOLATION})
        for kind in sorted(set(kinds)):
            result = await session.execute(
                text(rebuild_sql(_BY_KIND[kind])).bindparams(_P), {'p': project}
            )
            corrected[kind] = int(result.rowcount)  # type: ignore[attr-defined]  # a DML result
    return corrected


_PART = bindparam('part', type_=UUID(as_uuid=True))
_CURRENT_ITEM_RUN = text(
    "SELECT id FROM near_dup_runs WHERE project_id = :p AND level = 'item' AND status = 'current'"
).bindparams(_P)
_PARTITION_TARGET = text('SELECT target FROM cluster_partitions WHERE id = :part').bindparams(_PART)


async def fill_partition(
    factory: async_sessionmaker[AsyncSession], project: uuid.UUID, partition_id: uuid.UUID
) -> dict[int, int]:
    """Insert the correcting deltas of the cluster kinds 7 to 10 for one partition (15b 6.7 step 3).

    The same difference as :func:`rebuild_tallies` (true count minus the ``_now`` view), restricted
    to the partition and run in one ``REPEATABLE READ`` transaction. A box partition has no
    summary and gets none. Kind 10 is filled against the project's current item run, if any.
    """
    corrected: dict[int, int] = {}
    async with factory() as session, project_tx(session, project):
        await session.connection(execution_options={'isolation_level': REBUILD_ISOLATION})
        target = (await session.execute(_PARTITION_TARGET, {'part': partition_id})).scalar_one()
        if target != 'item':
            return corrected
        run = (await session.execute(_CURRENT_ITEM_RUN, {'p': project})).scalar_one_or_none()
        params = {'p': project, 'part': partition_id, 'run': run}
        for kind, sql in zip(cluster_sql.CLUSTER_KINDS, cluster_sql.fill_statements(), strict=True):
            if kind == tallies.KIND_CLUSTER_DUP and run is None:
                continue
            result = await session.execute(text(sql).bindparams(_P, _PART), params)
            corrected[kind] = int(result.rowcount)  # type: ignore[attr-defined]  # a DML result
    return corrected


async def compact_all(
    factory: async_sessionmaker[AsyncSession], project: uuid.UUID, *, batch: int = BATCH
) -> int:
    """Compact the project's pending deltas, one transaction per batch, until none is left; the
    rows moved. Meant for the partition fill, which needs its own corrections folded in."""
    total = 0
    while True:
        async with factory() as session, project_tx(session, project):
            moved = await compact_batch(session, project, batch=batch)
        total += moved
        if moved < batch:
            return total


async def write_partition_cards(session: AsyncSession, partition_id: uuid.UUID) -> int:
    """Write the card of every cluster of the partition from its base rows, in one statement
    (15b 6.7 step 3); the number of cards written."""
    result = await session.execute(
        text(cluster_sql.partition_cards()).bindparams(_PART), {'part': partition_id}
    )
    return int(result.rowcount)  # type: ignore[attr-defined]  # a DML result


_OWN_XID = text('SELECT pg_current_xact_id()::text')

# A snapshot lists only the in-progress ids below its xmax, and xmax is the last COMPLETED id plus one:
# a writer with the newest id is not listed. Every id from xmax up to this transaction's own (assigned
# before the snapshot, so above every earlier writer) is therefore in flight by construction.
_UNDRAINED = text(
    'SELECT count(*) FROM ('
    ' SELECT x.xid FROM pg_snapshot_xip(CAST(:snapshot AS pg_snapshot)) AS x(xid)'
    ' UNION ALL'
    ' SELECT CAST(CAST(g.n AS text) AS xid8) FROM generate_series('
    '  CAST(CAST(pg_snapshot_xmax(CAST(:snapshot AS pg_snapshot)) AS text) AS bigint),'
    '  CAST(:own AS bigint) - 1) AS g(n)'
    ') AS c(xid) WHERE c.xid < CAST(CAST(CAST(:own AS bigint) AS text) AS xid8) AND pg_xact_status(c.xid) = :running'
)


async def wait_for_writers(session: AsyncSession, *, timeout_s: float) -> bool:
    """Wait until every transaction in flight now has ended (15b section 6.7, step 2).

    A writer that read the cluster activation row before it changed has already written its state
    rows, so it holds a transaction id below the id this transaction takes first; once none of the
    ids from the snapshot's in-progress list and from its ``xmax`` up to that id is ``in progress``
    no such writer is left. ``False`` on timeout: the caller leaves its work pending.
    """
    own = (await session.execute(_OWN_XID)).scalar_one()
    snapshot = (await session.execute(text('SELECT pg_current_snapshot()::text'))).scalar_one()
    deadline = time.monotonic() + timeout_s
    while True:
        params = {'snapshot': snapshot, 'own': own, 'running': 'in progress'}
        running = (await session.execute(_UNDRAINED, params)).scalar_one()
        if not running:
            return True
        if time.monotonic() >= deadline:
            return False
        await asyncio.sleep(WAIT_POLL_S)
