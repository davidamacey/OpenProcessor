"""Plans of the auto-label loop's reads of its pinned partition (pending the wave run: needs
PostgreSQL 18; plan 15b row 77).

The partition is seeded at 60,000 members in 300 clusters, one item_state row each (a tenth held out,
a tenth validated, a tenth set aside) beside nine older partitions of the same shape, and analysed; the
planner is left at its defaults, so a sequential scan shows when an index is not used. Pass rule: the
survey (one ``GROUP BY cluster_uid``) reads the members through the membership index and the state rows
by their primary key; one cluster's members come through the member index; the cluster of given items
is the membership primary key; the roots come in display order from the partition's own index.
"""

from __future__ import annotations

import asyncio
import secrets
import uuid
from typing import TYPE_CHECKING, Any, cast

import psycopg
import pytest
from _app_plan import app_explain
from _research_seed import make_identity, make_partition, make_project
from sqlalchemy.dialects import postgresql

from src.db.repos import loop_partition_reads as reads


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

pytestmark = pytest.mark.db

MEMBERS = 60_000
CLUSTERS = 300
HISTORY = 9


class _Recorder:
    """Stands in for the session: keeps the statements the repository function sends."""

    def __init__(self) -> None:
        self.statements: list[tuple[Any, Any]] = []

    async def execute(self, statement: Any, params: Any = None) -> Any:
        self.statements.append((statement, params))
        return []


def _plan(conn: Any, call: Any) -> str:
    recorder = _Recorder()
    asyncio.run(call(cast('AsyncSession', recorder)))
    [(statement, params)] = recorder.statements
    compiled = statement.compile(dialect=postgresql.psycopg.dialect())
    values = {**compiled.params, **(params or {})}
    return '\n'.join(r[0] for r in app_explain(conn, 'EXPLAIN ' + str(compiled), values))


@pytest.fixture(scope='module')
def seeded(pg):
    """``(connection, partition id, one cluster uid, project id, item keys of a cluster)``."""
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = make_project(conn, f'plan-{uuid.uuid4().hex[:8]}')
        first = secrets.randbelow(10**6) * MEMBERS + 9_000_000
        conn.execute('SET session_replication_role = replica')
        conn.execute(
            'INSERT INTO item_state (item_key, project_id, photo_key, crop_id, bbox, area, rank, '
            'geometry_source, geometry_revision, region_revision, class_validated, holdout, '
            'excluded, created_at, updated_at) '
            "SELECT %s + g, %s, g, gen_random_uuid(), '{0,0,1,1}', 1, 1, 'detector', 1, 1, "
            'g %% 10 = 1, g %% 10 = 2, g %% 10 = 3, now(), now() FROM generate_series(1, %s) g',
            (first, project, MEMBERS),
        )
        uids = [make_identity(conn, project) for _ in range(CLUSTERS)]
        served = None
        for _ in range(HISTORY + 1):
            partition = make_partition(conn, project)
            conn.execute(
                'INSERT INTO partition_clusters (partition_id, cluster_uid, project_id, display_no, '
                "transition, size) SELECT %s, u.uid, %s, u.n, 'new', 1 "
                'FROM unnest(%s::uuid[]) WITH ORDINALITY AS u(uid, n)',
                (partition, project, [str(u) for u in uids]),
            )
            conn.execute(
                'INSERT INTO cluster_memberships (partition_id, project_id, subject_key, '
                'cluster_uid, state, score) '
                "SELECT %s, %s, %s + g, (%s::uuid[])[1 + g %% %s], 'assigned', 0.5 "
                'FROM generate_series(1, %s) g',
                (partition, project, first, [str(u) for u in uids], CLUSTERS, MEMBERS),
            )
            served = partition
        for table in ('item_state', 'cluster_memberships', 'partition_clusters'):
            conn.execute(f'ANALYZE {table}')
        yield conn, served, uids[0], project, first


def test_the_survey_reads_the_partitions_members_through_the_membership_keys(seeded) -> None:
    conn, partition, _uid, project, _first = seeded
    plan = _plan(conn, lambda s: reads.survey_roots(s, project, partition, cluster_uids=None))
    # every member is read, so the project's state rows may be read by one pass (a hash join); the
    # nine older partitions beside the served one are never read
    assert 'Seq Scan on cluster_memberships' not in plan, plan
    assert 'pk_cluster_memberships' in plan or 'ix_cluster_memberships_cluster' in plan, plan
    assert 'GroupAggregate' in plan or 'HashAggregate' in plan, plan


def test_the_survey_of_named_roots_walks_the_member_index_and_reads_each_state_by_key(
    seeded,
) -> None:
    conn, partition, uid, project, _first = seeded
    plan = _plan(conn, lambda s: reads.survey_roots(s, project, partition, cluster_uids=[uid]))
    assert 'ix_cluster_memberships_cluster' in plan, plan
    assert 'pk_item_state' in plan, plan
    assert 'Seq Scan' not in plan, plan


def test_one_clusters_members_come_through_the_member_index_and_the_state_key(seeded) -> None:
    conn, partition, uid, project, _first = seeded
    plan = _plan(conn, lambda s: reads.root_members(s, project, partition, uid))
    assert 'ix_cluster_memberships_cluster' in plan, plan
    assert 'pk_item_state' in plan, plan
    assert 'Seq Scan on item_state' not in plan, plan
    assert 'Seq Scan on cluster_memberships' not in plan, plan


def test_the_cluster_of_given_items_is_the_membership_primary_key(seeded) -> None:
    conn, partition, _uid, _project, first = seeded
    plan = _plan(
        conn, lambda s: reads.member_roots(s, partition, [first + 1, first + 2, first + 3])
    )
    assert 'pk_cluster_memberships' in plan, plan
    assert 'Seq Scan' not in plan, plan


def test_the_roots_come_in_display_order_from_the_partitions_own_index(seeded) -> None:
    conn, partition, _uid, _project, _first = seeded
    plan = _plan(conn, lambda s: reads.partition_roots(s, partition))
    assert 'uq_partition_clusters_display_no' in plan, plan
    assert 'Seq Scan' not in plan, plan
    assert 'Sort' not in plan, plan
