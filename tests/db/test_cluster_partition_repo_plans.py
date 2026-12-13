"""The partition repository's reads and its membership copy (pending the wave run: needs PostgreSQL 18).

The one-partition and list reads name the partition by key and answer from the project's rows only;
the membership move reads the staging table, never ``cluster_memberships``; the copy lands every
member of a partition.
"""

from __future__ import annotations

import uuid

import psycopg
import pytest
from _app_plan import as_app
from _research_seed import make_partition, make_project

from src.db.repos import cluster_partitions
from src.db.session import async_session_factory, project_tx


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


@pytest.fixture
def seeded(pg_env):
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        project = make_project(conn, f'cpr-{uuid.uuid4().hex[:8]}')
        partition = make_partition(conn, project)
        conn.execute('ANALYZE cluster_partitions')
        yield pg_env, conn, project, partition


@pytest.mark.asyncio
async def test_the_partition_and_the_list_read_the_projects_rows(seeded) -> None:
    _pg, _conn, project, partition = seeded
    async with async_session_factory()() as session, project_tx(session, project):
        one = await cluster_partitions.select_partition(session, partition)
        rows = await cluster_partitions.select_partitions(session, target=None, limit=50)
    assert one is not None
    assert one[0] == partition
    assert [r[0] for r in rows] == [partition]


@pytest.mark.asyncio
async def test_the_copy_lands_every_member_of_the_partition(seeded) -> None:
    _pg, conn, project, partition = seeded
    uid = uuid.uuid4()
    members = [(key, uid, 'assigned', 0.9, 0.1) for key in range(1, 101)]
    async with async_session_factory()() as session, project_tx(session, project):
        await cluster_partitions.copy_memberships(session, partition, project, members)
    row = conn.execute(
        'SELECT count(*) FROM cluster_memberships WHERE partition_id = %s', (partition,)
    ).fetchone()
    assert row == (100,)


def test_the_membership_move_reads_only_the_staging_table(seeded) -> None:
    _pg, conn, project, partition = seeded
    move = cluster_partitions.MOVE_STAGING.replace(':partition', '%(partition)s').replace(
        ':project', '%(project)s'
    )
    with as_app(conn, project) as app:
        app.execute(cluster_partitions.CREATE_STAGING)
        plan = app.execute('EXPLAIN ' + move, {'partition': partition, 'project': project})
        text = '\n'.join(r[0] for r in plan.fetchall())
    assert 'Seq Scan on cluster_memberships ' not in text, text
