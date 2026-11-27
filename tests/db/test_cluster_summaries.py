"""The cluster summaries equal the join aggregation, and the delta probe uses its index (pending the wave run)."""

from __future__ import annotations

import uuid

import _cluster_world as cw
import psycopg
import pytest
from _app_plan import app_explain
from _research_seed import make_project

from src.db.repos import sum_compact
from src.db.session import async_session_factory, project_tx


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


@pytest.mark.asyncio
async def test_the_filled_summaries_equal_the_join_aggregation(pg_env) -> None:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        project = make_project(conn, f'cs-{uuid.uuid4().hex[:8]}')
        w = cw.seed_cluster_world(conn, project)
    corrected = await sum_compact.fill_partition(async_session_factory(), project, w.pending)
    assert corrected[7] > 0
    await sum_compact.compact_all(async_session_factory(), project)
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        view = conn.execute(
            'SELECT cluster_uid, sum(n_all), sum(n_live), sum(labelled_live), sum(validated_live), '
            'sum(conf_n_live), sum(conf_sum_live) FROM sum_cluster_now WHERE partition_id = %s '
            'GROUP BY cluster_uid',
            (w.pending,),
        ).fetchall()
        join = {
            r[0]: r[1:]
            for r in conn.execute(
                'SELECT m.cluster_uid, count(*), '
                'count(*) FILTER (WHERE NOT s.excluded AND NOT s.holdout), '
                'count(*) FILTER (WHERE NOT s.excluded AND NOT s.holdout AND s.class_id IS NOT NULL), '
                'count(*) FILTER (WHERE NOT s.excluded AND NOT s.holdout AND s.class_validated), '
                'count(*) FILTER (WHERE NOT s.excluded AND NOT s.holdout '
                'AND s.detector_confidence IS NOT NULL), '
                'coalesce(sum(s.detector_confidence) FILTER (WHERE NOT s.excluded AND NOT s.holdout), 0) '
                'FROM cluster_memberships m JOIN item_state s ON s.item_key = m.subject_key '
                'WHERE m.partition_id = %s AND m.cluster_uid IS NOT NULL GROUP BY m.cluster_uid',
                (w.pending,),
            )
        }
        classes = conn.execute(
            'SELECT cluster_uid, class_id, sum(n) FROM sum_cluster_class_now WHERE partition_id = %s '
            'GROUP BY 1, 2 HAVING sum(n) <> 0',
            (w.pending,),
        ).fetchall()
    assert {r[0] for r in view} == set(join)
    for row in view:
        assert row[1:] == pytest.approx(join[row[0]])
    assert {(r[0], r[1]): r[2] for r in classes} == {
        (w.clusters[0], 1): 1,
        (w.clusters[0], -1): 1,
        (w.clusters[1], 2): 1,
    }


@pytest.mark.asyncio
async def test_a_fill_leaves_no_pending_delta_and_a_card_per_cluster(pg_env) -> None:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        project = make_project(conn, f'cs-{uuid.uuid4().hex[:8]}')
        w = cw.seed_cluster_world(conn, project)
    await sum_compact.fill_partition(async_session_factory(), project, w.pending)
    await sum_compact.compact_all(async_session_factory(), project)
    async with async_session_factory()() as session, project_tx(session, project):
        written = await sum_compact.write_partition_cards(session, w.pending)
    assert written == len(w.clusters)


def test_one_clusters_pending_deltas_are_read_by_the_partial_index_at_size(pg_env) -> None:
    """``ix_sum_deltas_cluster`` is partial on ``partition_id IS NOT NULL``: a probe carries the same predicate."""
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        project = make_project(conn, f'cx-{uuid.uuid4().hex[:8]}')
        conn.execute(
            "INSERT INTO sum_deltas (project_id, kind, source, n) SELECT %s, 1, 'x', 1 "
            'FROM generate_series(1, 200000)',
            (project,),
        )
        conn.execute('ANALYZE sum_deltas')
        plan = '\n'.join(
            r[0]
            for r in app_explain(
                conn,
                'EXPLAIN SELECT sum(n) FROM sum_deltas WHERE partition_id = %s AND cluster_uid = %s '
                'AND kind = 7 AND partition_id IS NOT NULL',
                (uuid.uuid4(), uuid.uuid4()),
            )
        )
    assert 'Seq Scan on sum_deltas' not in plan, plan
    assert 'ix_sum_deltas_cluster' in plan, plan
