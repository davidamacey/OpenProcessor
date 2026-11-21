"""The partition fill: summaries first, then the pointer (15b 6.7; pending the wave run).

The first test also holds the plan: the fill's membership read of one partition among many uses an
index of ``cluster_memberships`` (X22 or the primary key), never a sequential scan, at size with
``ANALYZE`` and the planner left alone.
"""

from __future__ import annotations

import uuid

import _cluster_world as cw
import psycopg
import pytest
from _research_seed import add_cluster, make_identity, make_partition, make_project

from src.db.session import async_session_factory, project_tx
from src.services.clustering import activation, fill
from src.services.clustering.partitions import get_partition


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


@pytest.fixture
def world(pg_env):
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        project = make_project(conn, f'pf-{uuid.uuid4().hex[:8]}')
        return pg_env, cw.seed_cluster_world(conn, project)


def _cards(pg, world: cw.ClusterWorld) -> dict[uuid.UUID, tuple]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        rows = conn.execute(
            'SELECT cluster_uid, n_all, n_live, labelled_live, validated_live, conf_n_live, '
            'conf_sum_live, needs_review FROM sum_cluster_card WHERE partition_id = %s',
            (world.pending,),
        ).fetchall()
    return {r[0]: r[1:] for r in rows}


@pytest.mark.asyncio
async def test_the_pointer_flips_only_after_the_summaries_are_filled(world) -> None:
    pg, w = world
    served = await fill.fill_and_serve(async_session_factory(), w.project, w.pending, timeout_s=30)
    assert served == fill.SERVING
    cards = _cards(pg, w)
    for index, uid in enumerate(w.clusters):
        want = cw.expected_cluster(index)
        n_all, n_live, labelled, validated, conf_n, conf_sum, needs = cards[uid]
        assert (n_all, n_live, labelled, validated, conf_n) == (
            want['n_all'], want['n_live'], want['labelled_live'], want['validated_live'],
            want['conf_n_live'],
        )  # fmt: skip
        assert conf_sum == pytest.approx(want['conf_sum_live'])
        assert needs == want['n_live'] - want['validated_live']
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            'SELECT serving_partition_id, pending_partition_id FROM cluster_activations '
            'WHERE project_id = %s',
            (w.project,),
        ).fetchone()
    assert row == (w.pending, None)


async def _view(project: uuid.UUID, partition: uuid.UUID):
    async with async_session_factory()() as session, project_tx(session, project):
        return await get_partition(session, partition)


@pytest.mark.asyncio
@pytest.mark.parametrize('first_activation', [False, True])
async def test_a_filling_partition_answers_filling_and_never_a_partial_count(
    world, first_activation: bool
) -> None:
    """Ruling 6c: until the fill ends the run's counts are unknown (null), not partial numbers.
    A first activation is serving and pending at once; it answers filling too."""
    pg, w = world
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'UPDATE cluster_partitions SET n_items = 6, n_clusters = 2, n_review = 3, '
            'n_unassigned = 1 WHERE id = %s',
            (w.pending,),
        )
        if first_activation:
            conn.execute(
                'UPDATE cluster_activations SET serving_partition_id = %s WHERE project_id = %s',
                (w.pending, w.project),
            )
    filling = await _view(w.project, w.pending)
    assert filling is not None
    assert filling.filling is True
    assert filling.serving is first_activation
    assert (filling.n_items, filling.n_clusters, filling.n_review, filling.n_unassigned) == (
        None, None, None, None,
    )  # fmt: skip
    served = await fill.fill_and_serve(async_session_factory(), w.project, w.pending, timeout_s=30)
    assert served == fill.SERVING
    done = await _view(w.project, w.pending)
    assert done is not None
    assert done.filling is False
    assert done.serving is True
    assert (done.n_items, done.n_clusters, done.n_review, done.n_unassigned) == (6, 2, 3, 1)


@pytest.mark.asyncio
async def test_a_second_fill_changes_nothing(world) -> None:
    pg, w = world
    await fill.fill_and_serve(async_session_factory(), w.project, w.pending, timeout_s=30)
    before = _cards(pg, w)
    served = await fill.fill_and_serve(async_session_factory(), w.project, w.pending, timeout_s=30)
    assert served == fill.SUPERSEDED  # nothing is pending any more: the flip finds no row
    assert _cards(pg, w) == before
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        assert conn.execute(
            'SELECT count(*) FROM sum_deltas WHERE project_id = %s', (w.project,)
        ).fetchone() == (0,)


@pytest.mark.asyncio
async def test_a_fill_for_a_partition_that_is_not_ready_is_refused(world) -> None:
    _, w = world
    with pytest.raises(activation.PartitionNotReadyError):
        async with async_session_factory()() as session, project_tx(session, w.project):
            await activation.flip_serving(session, project=w.project, partition_id=uuid.uuid4())


def test_the_fill_reads_one_partition_by_an_index_at_size(pg_env) -> None:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        project = make_project(conn, f'pp-{uuid.uuid4().hex[:8]}')
        uid = make_identity(conn, project)
        target = None
        for _ in range(50):
            partition = make_partition(conn, project)
            add_cluster(conn, partition, uid, 1)
            conn.execute(
                'INSERT INTO cluster_memberships (partition_id, project_id, subject_key, cluster_uid, '
                "state, score) SELECT %s, %s, g, %s, 'assigned', 0.5 FROM generate_series(1, 4000) g",
                (partition, project, uid),
            )
            target = target or partition
        conn.execute('ANALYZE cluster_memberships')
        plan = '\n'.join(
            r[0]
            for r in conn.execute(
                'EXPLAIN SELECT m.subject_key FROM cluster_memberships m WHERE m.partition_id = %s '
                'AND m.cluster_uid IS NOT NULL',
                (target,),
            )
        )
    assert 'Seq Scan on cluster_memberships' not in plan, plan
    assert 'cluster_memberships' in plan
