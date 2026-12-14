"""Plans of the record-store reads and writes of ``records`` as the application role (needs PostgreSQL 18).

Each function runs on a real session in ``project_tx`` (the application role under forced row-level security)
and the statements the driver got are explained as that role. A project with 20,000 label operations and 20,000
holdout freezes sits beside another's, so a project's page reads its own range of the index: holdout freezes by
``uq_holdout_current`` (the current one) or the primary key, label operations by ``ix_label_operations_recent``
or the primary key, the state markers by the primary key ``(project_id, key)``.
"""

from __future__ import annotations

import uuid

import pytest
from _research_seed import make_project
from _site_plan import bulk_projects, connect, reads_by_index, run_real

from src.db.repos import records


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

ROWS = 20_000


@pytest.fixture(scope='module')
def world(pg):
    with connect(pg) as conn:
        mine, other = make_project(conn, 'rec-a'), make_project(conn, 'rec-b')
        for project in (mine, other):
            conn.execute(
                'INSERT INTO label_operations (project_id, kind, status, params, created_by, created_at) '
                "SELECT %s, 'label', 'written', '{}', 'test', now() - g * interval '1 second' "
                'FROM generate_series(1, %s) g',
                (project, ROWS),
            )
            conn.execute(
                'INSERT INTO holdout_freezes (project_id, is_current, source, item_count, frozen_by) '
                "SELECT %s, g = 1, 'random', g, 'test' FROM generate_series(1, %s) g",
                (project, ROWS),
            )
            conn.execute(
                'INSERT INTO project_state (project_id, key, value) VALUES (%s, %s, %s::jsonb)',
                (project, 'cluster_refresh', '{}'),
            )
        filler = bulk_projects(conn, 5_000, 'recst')
        conn.execute(
            "INSERT INTO project_state (project_id, key, value) SELECT unnest(%s::uuid[]), 'cluster_refresh', '{}'",
            (filler,),
        )
        for table in ('label_operations', 'holdout_freezes', 'project_state'):
            conn.execute(f'ANALYZE {table}')
        yield conn, mine


def _no_scan(plans: list[str], *tables: str) -> None:
    for plan in plans:
        for table in tables:
            assert f'Seq Scan on {table}' not in plan, plan


def test_the_current_freeze_is_read_by_its_unique_index(world) -> None:
    conn, project = world
    found, plans = run_real(conn, project, lambda s: records.current_holdout_freeze(s, project))
    assert found is not None
    assert 'uq_holdout_current' in plans[0], plans[0]
    _no_scan(plans, 'holdout_freezes')


def test_the_freeze_history_is_the_newest_page_of_the_key(world) -> None:
    conn, project = world
    found, plans = run_real(
        conn, project, lambda s: records.list_holdout_freezes(s, project, limit=50)
    )
    assert len(found) == 50
    reads_by_index(plans[0], 'holdout_freezes')


def test_a_freeze_locks_the_project_demotes_the_current_and_inserts(world) -> None:
    conn, project = world
    found, plans = run_real(
        conn,
        project,
        lambda s: records.freeze_holdout(s, project, source='random', item_count=3, frozen_by='t'),
    )
    assert found.is_current
    reads_by_index(plans[0], 'projects')
    assert 'uq_holdout_current' in plans[1], plans[1]
    _no_scan(plans, 'holdout_freezes', 'projects')


def test_forgetting_a_freeze_deletes_by_its_key(world) -> None:
    conn, project = world
    victim = conn.execute(
        'SELECT id FROM holdout_freezes WHERE project_id = %s AND NOT is_current LIMIT 1',
        (project,),
    ).fetchone()[0]
    found, plans = run_real(
        conn, project, lambda s: records.forget_holdout_freeze(s, project, victim)
    )
    assert found is True
    reads_by_index(plans[0], 'holdout_freezes')


def test_a_new_operation_id_reads_no_table(world) -> None:
    conn, project = world
    found, plans = run_real(conn, project, records.new_label_operation_id)
    assert isinstance(found, uuid.UUID)
    assert 'Seq Scan' not in plans[0], plans[0]


def test_an_operation_is_read_and_locked_by_its_key(world) -> None:
    conn, project = world
    op = conn.execute(
        'SELECT id FROM label_operations WHERE project_id = %s LIMIT 1', (project,)
    ).fetchone()[0]
    found, plans = run_real(conn, project, lambda s: records.get_label_operation(s, project, op))
    assert found is not None
    reads_by_index(plans[0], 'label_operations')
    status, plans = run_real(
        conn, project, lambda s: records.lock_label_operation_status(s, project, op)
    )
    assert status == 'written'
    reads_by_index(plans[0], 'label_operations')


@pytest.mark.parametrize('after', [False, True])
def test_the_operations_page_walks_the_recent_index(world, after) -> None:
    conn, project = world
    cursor = (
        conn.execute(
            'SELECT id FROM label_operations WHERE project_id = %s ORDER BY id DESC OFFSET 5000 LIMIT 1',
            (project,),
        ).fetchone()[0]
        if after
        else None
    )
    found, plans = run_real(
        conn,
        project,
        lambda s: records.list_label_operations(
            s, project, limit=50, after=cursor, kinds=['label']
        ),
    )
    assert len(found) == 50
    reads_by_index(plans[0], 'label_operations')


def test_saving_an_operation_updates_by_its_key(world) -> None:
    conn, project = world
    op = conn.execute(
        'SELECT id FROM label_operations WHERE project_id = %s LIMIT 1', (project,)
    ).fetchone()[0]
    _, plans = run_real(
        conn,
        project,
        lambda s: records.save_label_operation(s, project, op, status='written', params={'k': 1}),
    )
    reads_by_index(plans[0], 'label_operations')


def test_the_kinds_of_operations_read_by_key(world) -> None:
    conn, project = world
    ops = [
        str(r[0])
        for r in conn.execute(
            'SELECT id FROM label_operations WHERE project_id = %s LIMIT 20', (project,)
        )
    ]
    found, plans = run_real(conn, project, lambda s: records.kinds_of_operations(s, project, ops))
    assert len(found) == 20
    reads_by_index(plans[0], 'label_operations')


def test_a_state_marker_is_read_and_written_by_its_key(world) -> None:
    conn, project = world
    found, plans = run_real(
        conn, project, lambda s: records.get_project_state(s, project, 'cluster_refresh')
    )
    assert found is not None
    reads_by_index(plans[0], 'project_state')
    revision, plans = run_real(
        conn,
        project,
        lambda s: records.put_project_state(
            s, project, 'cluster_refresh', {'n': 1}, expected_revision=found.revision
        ),
    )
    assert revision == found.revision + 1
    reads_by_index(plans[0], 'project_state')
