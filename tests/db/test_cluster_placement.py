"""The placement join reads ``cluster_memberships`` by X22 and never scans it (pending the wave run).

P8 (15b): a page on a membership sort joins ``item_state`` to the serving partition's memberships. The
membership writes and the ``tally_context`` read of lane S6a step 4 are tested beside it when that
step lands.
"""

from __future__ import annotations

import uuid

import psycopg
import pytest
from _research_seed import add_cluster, make_identity, make_partition, make_project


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
        plan = '\n'.join(r[0] for r in conn.execute(P8, (partitions[0], uids[3])))
    assert 'ix_cluster_memberships_cluster' in plan, plan
    assert 'Seq Scan on cluster_memberships' not in plan, plan
