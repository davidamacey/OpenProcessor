"""Plans of the cluster screens' reads of the serving partition (pending the wave run: needs PostgreSQL 18).

A cluster's members are read by X22 ``ix_cluster_memberships_cluster`` and the cluster-fit sorts by
X23 ``ix_cluster_memberships_score`` (15a section 2.6, 15b P8); neither holds a sequential scan of
``cluster_memberships``. The partition is seeded at 60,000 members in 300 clusters and analysed;
the planner is left at its defaults, so a sequential scan shows when an index is not used.
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
from _research_seed import make_partition, make_project


pytestmark = pytest.mark.db

MEMBERS = 60_000
CLUSTERS = 300


@pytest.fixture(scope='module')
def seeded(pg):
    """``(connection, partition id, one cluster uid)`` of an analysed partition of its own."""
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = make_project(conn, f'plan-{uuid.uuid4().hex[:8]}')
        partition = make_partition(conn, project)
        conn.execute(
            'INSERT INTO cluster_memberships (partition_id, project_id, subject_key, cluster_uid, '
            'state, score) '
            'SELECT %s, %s, g, md5((g %% %s)::text)::uuid, %s, (g %% 1000) / 1000.0 '
            'FROM generate_series(1, %s) g',
            (partition, project, CLUSTERS, 'assigned', MEMBERS),
        )
        conn.execute('ANALYZE cluster_memberships')
        row = conn.execute(
            'SELECT cluster_uid FROM cluster_memberships WHERE partition_id = %s LIMIT 1',
            (partition,),
        ).fetchone()
        assert row is not None
        yield conn, partition, row[0]


def explain(conn: Any, sql: str, params: dict[str, Any]) -> str:
    plan = conn.execute('EXPLAIN ' + sql, params)
    return '\n'.join(r[0] for r in plan.fetchall())


def test_a_clusters_members_are_read_by_the_member_index_in_score_order(seeded) -> None:
    conn, partition, uid = seeded
    plan = explain(
        conn,
        'SELECT subject_key, score FROM cluster_memberships '
        'WHERE partition_id = %(p)s AND cluster_uid = %(u)s '
        'ORDER BY score DESC NULLS LAST, subject_key DESC LIMIT 51',
        {'p': partition, 'u': uid},
    )
    assert 'ix_cluster_memberships_cluster' in plan, plan
    assert 'Seq Scan' not in plan, plan
    assert 'Sort' not in plan, plan


def test_the_cluster_fit_sort_walks_the_score_index(seeded) -> None:
    conn, partition, _uid = seeded
    plan = explain(
        conn,
        'SELECT subject_key, score FROM cluster_memberships '
        'WHERE partition_id = %(p)s AND score IS NOT NULL '
        'ORDER BY score, subject_key LIMIT 51',
        {'p': partition},
    )
    assert 'ix_cluster_memberships_score' in plan, plan
    assert 'Seq Scan' not in plan, plan
    assert 'Sort' not in plan, plan


def test_the_cluster_filter_probes_the_member_index_for_the_named_clusters(seeded) -> None:
    conn, partition, uid = seeded
    plan = explain(
        conn,
        'SELECT m.subject_key FROM cluster_memberships m '
        'WHERE m.partition_id = %(p)s AND m.cluster_uid = ANY(%(u)s::uuid[])',
        {'p': partition, 'u': [str(uid)]},
    )
    assert 'ix_cluster_memberships_cluster' in plan, plan
    assert 'Seq Scan' not in plan, plan
