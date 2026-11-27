"""The placement join reads ``cluster_memberships`` by X22 and never scans it (pending the wave run).

P8 (15b): a page on a membership sort joins ``item_state`` to the serving partition's memberships. The
membership writes and the ``tally_context`` read of lane S6a step 4 are tested beside it when that
step lands.
"""

from __future__ import annotations

import uuid

import _cluster_world as cw
import psycopg
import pytest
from _app_plan import app_explain
from _research_seed import add_cluster, make_identity, make_partition, make_project

from src.db.repos import state
from src.db.repos.placements import NewMembership, insert_memberships
from src.db.session import async_session_factory, project_tx
from src.domain.tallies import Membership


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

P8 = (
    'EXPLAIN SELECT m.subject_key, m.score FROM cluster_memberships m '
    'WHERE m.partition_id = %s AND m.cluster_uid = %s '
    'ORDER BY m.score DESC NULLS LAST, m.subject_key DESC LIMIT 51'
)


def test_a_clusters_members_in_score_order_are_read_by_x22_at_size(pg_env) -> None:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        project = make_project(conn, f'pl-{uuid.uuid4().hex[:8]}')
        uids = [make_identity(conn, project) for _ in range(20)]
        partitions = []
        for _ in range(10):
            partition = make_partition(conn, project)
            for number, uid in enumerate(uids, start=1):
                add_cluster(conn, partition, uid, number)
            conn.execute(
                'INSERT INTO cluster_memberships (partition_id, project_id, subject_key, cluster_uid, '
                "state, score) SELECT %s, %s, g, (%s::uuid[])[1 + g %% 20], 'assigned', (g %% 997) / 997.0 "
                'FROM generate_series(1, 20000) g',
                (partition, project, uids),
            )
            partitions.append(partition)
        conn.execute('ANALYZE cluster_memberships')
        plan = '\n'.join(r[0] for r in app_explain(conn, P8, (partitions[0], uids[3])))
    assert 'ix_cluster_memberships_cluster' in plan, plan
    assert 'Seq Scan on cluster_memberships' not in plan, plan


@pytest.mark.asyncio
async def test_the_tally_context_reads_the_serving_and_pending_memberships_of_the_items(
    pg_env,
) -> None:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        project = make_project(conn, f'tc-{uuid.uuid4().hex[:8]}')
        w = cw.seed_cluster_world(conn, project)
    async with async_session_factory()() as session, project_tx(session, project):
        context = await state.tally_context(session, project, [], w.items)
    first, unassigned = w.items[0], w.items[5]
    by_partition = {m.partition_id: m.cluster_uid for m in context.memberships[first]}
    assert set(by_partition) == {w.serving, w.pending}
    assert by_partition[w.pending] == w.clusters[0]
    # in the pending partition the last item is unassigned (no cluster): only the serving row counts
    assert [m.partition_id for m in context.memberships[unassigned]] == [w.serving]


@pytest.mark.asyncio
async def test_a_placed_item_is_counted_in_its_cluster_in_the_placing_transaction(pg_env) -> None:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        project = make_project(conn, f'tp-{uuid.uuid4().hex[:8]}')
        w = cw.seed_cluster_world(conn, project)
    item = w.items[0]  # live, labelled, validated, detector 'car' with confidence 0.9
    new = NewMembership(w.pending, item + 1000, w.clusters[1], 'assigned', 0.8, 0.1)
    async with async_session_factory()() as session, project_tx(session, project):
        assert await insert_memberships(session, project, [new, new]) == 1  # a retry writes nothing
        counted = await state.tally_placements(
            session, project, {item: [Membership(w.pending, w.clusters[1], 0.8)]}
        )
    assert counted >= 1
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        kind7 = conn.execute(
            'SELECT n, m, conf_sum FROM sum_deltas WHERE project_id = %s AND kind = 7 '
            'AND partition_id = %s AND cluster_uid = %s AND detector_class_name = %s',
            (project, w.pending, w.clusters[1], 'car'),
        ).fetchall()
        stored = conn.execute(
            'SELECT count(*) FROM cluster_memberships WHERE partition_id = %s AND subject_key = %s',
            (w.pending, item + 1000),
        ).fetchone()
    assert [(n, list(m)) for n, m, _c in kind7] == [(1, [1, 1, 1, 1])]
    assert [c for _n, _m, c in kind7] == [pytest.approx(0.9)]
    assert stored == (1,)


MEMBERSHIPS_OF_ITEMS = (
    'EXPLAIN SELECT m.subject_key, m.partition_id, m.cluster_uid, m.score FROM cluster_memberships m '
    'WHERE m.partition_id = ANY(%s) AND m.subject_key = ANY(%s) AND m.cluster_uid IS NOT NULL '
    'ORDER BY m.subject_key, m.partition_id'
)


def test_the_memberships_of_changed_items_are_read_by_the_primary_key_at_size(pg_env) -> None:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        project = make_project(conn, f'pk-{uuid.uuid4().hex[:8]}')
        uids = [make_identity(conn, project) for _ in range(20)]
        partitions = []
        for _ in range(10):
            partition = make_partition(conn, project)
            for number, uid in enumerate(uids, start=1):
                add_cluster(conn, partition, uid, number)
            conn.execute(
                'INSERT INTO cluster_memberships (partition_id, project_id, subject_key, cluster_uid, '
                "state, score) SELECT %s, %s, g, (%s::uuid[])[1 + g %% 20], 'assigned', (g %% 997) / 997.0 "
                'FROM generate_series(1, 20000) g',
                (partition, project, uids),
            )
            partitions.append(partition)
        conn.execute('ANALYZE cluster_memberships')
        plan = '\n'.join(
            r[0] for r in app_explain(conn, MEMBERSHIPS_OF_ITEMS, (partitions[:2], [5, 77, 1234]))
        )
    assert 'Seq Scan on cluster_memberships' not in plan, plan
    assert 'cluster_memberships_pkey' in plan or 'pk_cluster_memberships' in plan, plan
