"""Plans of the kept-size statements of ``project_sizes`` as the application role (needs PostgreSQL 18).

The counter rows of a project are read and written by the primary key ``(project_id, kind, slot)``; a project
has one row per kind and slot, and other projects' rows sit beside them. The catalogue probes read no table.
"""

from __future__ import annotations

import pytest
from _research_seed import make_project
from _site_plan import assert_plan, connect, plan_of, reads_by_index, run

from src.db.repos import project_sizes as sizes


pytestmark = pytest.mark.db

KINDS = 20_000


@pytest.fixture(scope='module')
def world(pg):
    with connect(pg) as conn:
        mine, other = make_project(conn, 'sizes-a'), make_project(conn, 'sizes-b')
        for project in (mine, other):
            conn.execute(
                'INSERT INTO project_data_sizes (project_id, kind, slot, bytes, rows) '
                "SELECT %s, 'k' || g, 0, 10, 1 FROM generate_series(1, %s) g",
                (project, KINDS),
            )
        conn.execute('ANALYZE project_data_sizes')
        yield conn, mine


def test_the_sums_read_the_project_by_its_key(world) -> None:
    conn, project = world
    plan = plan_of(
        conn, sizes.SUMS_SQL, {'project': project, 'kinds': ['k1', 'k2']}, project=project
    )
    reads_by_index(plan, 'project_data_sizes')
    assert_plan(plan, never_scanned=('project_data_sizes',))


def test_the_kinds_of_a_project_read_its_key_range(world) -> None:
    conn, project = world
    plan = plan_of(conn, sizes.KINDS_SQL, {'project': project}, project=project)
    reads_by_index(plan, 'project_data_sizes')
    assert_plan(plan, never_scanned=('project_data_sizes',))


def test_the_index_bytes_read_the_catalogue_only(world) -> None:
    conn, project = world
    plan = plan_of(conn, sizes.INDEX_BYTES_SQL, {'names': ['items']}, project=project)
    assert 'Function Scan' in plan, plan
    assert_plan(
        plan,
        never_scanned=(
            'project_data_sizes',
            'items',
        ),
    )


def test_the_correction_is_one_upsert_on_the_key(world) -> None:
    conn, project = world
    plan = plan_of(
        conn,
        sizes.CORRECT_SQL,
        {'project': project, 'kind': 'k5', 'bytes': 1, 'rows': 1},
        project=project,
    )
    assert 'Conflict Arbiter Indexes: pk_project_data_sizes' in plan, plan


def test_forgetting_a_kind_deletes_by_the_key(world) -> None:
    conn, project = world
    plan = plan_of(conn, sizes.FORGET_SQL, {'project': project, 'kind': 'k5'}, project=project)
    reads_by_index(plan, 'project_data_sizes')
    assert_plan(plan, never_scanned=('project_data_sizes',))


def test_the_kinds_whose_table_exists_read_the_catalogue_only(world) -> None:
    conn, project = world
    found, plans = run(conn, project, lambda s: sizes.tables_present(s, ['items', 'text_lines']))
    assert found == ['items', 'text_lines']
    [plan] = plans
    assert 'Function Scan' in plan, plan
