"""Plans of the per-project settings reads and writes as the application role (needs PostgreSQL 18).

Settings, keymap, state markers and the projection state are one row per project (state: per project and key),
read and written by the primary key. Over 5,000 projects each statement reads one row by that key.
"""

from __future__ import annotations

import pytest
from _site_plan import assert_plan, bulk_projects, connect, reads_by_index, run_real

from src.db.repos import settings


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

PROJECTS = 5_000
KEY = 'cluster_refresh'


@pytest.fixture(scope='module')
def world(pg):
    with connect(pg) as conn:
        projects = bulk_projects(conn, PROJECTS, 'st')
        conn.execute(
            "INSERT INTO project_settings (project_id, updated_by) SELECT unnest(%s::uuid[]), 'test'",
            (projects,),
        )
        conn.execute(
            "INSERT INTO project_keymaps (project_id, updated_by) SELECT unnest(%s::uuid[]), 'test'",
            (projects,),
        )
        conn.execute(
            "INSERT INTO project_state (project_id, key, value) SELECT unnest(%s::uuid[]), %s, '{}'",
            (projects, KEY),
        )
        conn.execute(
            'INSERT INTO projection_states (project_id, projection_version, scope, n_points, '
            "n_components, metric, fitted_at) SELECT unnest(%s::uuid[]), 1, 'all', 10, 2, 'cosine', now()",
            (projects,),
        )
        for table in (
            'projects',
            'project_settings',
            'project_keymaps',
            'project_state',
            'projection_states',
        ):
            conn.execute(f'ANALYZE {table}')
        project = projects[PROJECTS // 2]
        yield conn, project


def test_the_settings_row_is_read_and_locked_by_the_project_key(world) -> None:
    conn, project = world
    for lock in (False, True):
        found, plans = run_real(
            conn, project, lambda s, lock=lock: settings.get_settings(s, project, for_update=lock)
        )
        assert found is not None
        reads_by_index(plans[0], 'project_settings')


def test_merging_library_keys_is_an_upsert_on_the_project_key(world) -> None:
    conn, project = world
    _, plans = run_real(
        conn, project, lambda s: settings.merge_library_keys(s, project, {'home': 'x'}, by='job')
    )
    assert 'Conflict Arbiter Indexes' in plans[0], plans[0]
    assert_plan(plans[0], never_scanned=('project_settings',))


def test_the_keymap_is_read_and_replaced_by_the_project_key(world) -> None:
    conn, project = world
    found, plans = run_real(conn, project, lambda s: settings.get_keymap(s, project))
    assert found is not None
    reads_by_index(plans[0], 'project_keymaps')
    _, plans = run_real(
        conn,
        project,
        lambda s: settings.put_keymap(s, project, overrides={}, expected_revision=found.revision),
    )
    reads_by_index(plans[0], 'project_keymaps')


def test_a_state_marker_is_read_and_replaced_by_its_key(world) -> None:
    conn, project = world
    found, plans = run_real(conn, project, lambda s: settings.get_state(s, project, KEY))
    assert found is not None
    reads_by_index(plans[0], 'project_state')
    _, plans = run_real(
        conn,
        project,
        lambda s: settings.put_state(s, project, KEY, {'n': 1}, expected_revision=found.revision),
    )
    reads_by_index(plans[0], 'project_state')


def test_the_projection_state_is_read_by_the_project_key(world) -> None:
    conn, project = world
    found, plans = run_real(conn, project, lambda s: settings.get_projection_state(s, project))
    assert found is not None
    reads_by_index(plans[0], 'projection_states')
