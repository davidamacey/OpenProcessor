"""The features of a project in ``project_settings.features`` as the application role (needs PostgreSQL 18; pending the
wave run): the upgrade's write reaches the row by its primary key, writes only where the project has no features, and
leaves a project that saved its own alone; the service's write and read go through the existing settings functions.
"""

from __future__ import annotations

import pytest
from _site_plan import assert_plan, bulk_projects, connect, run_real, run_real_sync

from src.db.repos import settings
from src.schemas.curation.project_features import ProjectFeatures, ProjectFeaturesPatch
from src.services.curation import project_features


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

DOCUMENT = ProjectFeatures(scores='on', select_diverse=True).model_dump(mode='json')


@pytest.fixture(scope='module')
def world(pg):
    with connect(pg) as conn:
        projects = bulk_projects(conn, 4, 'pf')
        conn.execute(
            "INSERT INTO project_settings (project_id, updated_by, features) VALUES (%s, 'test', %s::jsonb)",
            (projects[1], '{"scores": "shadow"}'),
        )
        conn.execute(
            "INSERT INTO project_settings (project_id, updated_by) VALUES (%s, 'test')",
            (projects[2],),
        )
        yield conn, projects


def test_the_upgrade_write_creates_a_missing_row_and_fills_a_null_features(world) -> None:
    conn, projects = world
    for project in (projects[0], projects[2]):
        wrote, plans = run_real_sync(
            conn,
            project,
            lambda s, project=project: settings.put_features_if_unset_sync(
                s, project, DOCUMENT, by='settings_import'
            ),
        )
        assert wrote is True
        assert_plan(plans[0], never_scanned=('project_settings',))
        stored = conn.execute(
            'SELECT features, revision FROM project_settings WHERE project_id = %s', (project,)
        ).fetchone()
        assert stored[0] == DOCUMENT


def test_the_upgrade_write_leaves_a_project_that_saved_its_features_alone(world) -> None:
    conn, projects = world
    wrote, _ = run_real_sync(
        conn,
        projects[1],
        lambda s: settings.put_features_if_unset_sync(
            s, projects[1], DOCUMENT, by='settings_import'
        ),
    )
    assert wrote is False
    assert conn.execute(
        'SELECT features FROM project_settings WHERE project_id = %s', (projects[1],)
    ).fetchone() == ({'scores': 'shadow'},)


def test_a_patch_merges_and_a_stale_patch_is_refused(world) -> None:
    conn, projects = world
    project = projects[3]
    saved, _ = run_real(
        conn,
        project,
        lambda s: project_features.save(
            s, project, ProjectFeaturesPatch(expected_revision=0, viz_projection=True)
        ),
    )
    assert saved.features.viz_projection is True
    assert saved.revision == 1
    with pytest.raises(Exception, match='revision'):
        run_real(
            conn,
            project,
            lambda s: project_features.save(
                s, project, ProjectFeaturesPatch(expected_revision=0, scores='on')
            ),
        )
    again, _ = run_real(
        conn,
        project,
        lambda s: project_features.save(
            s, project, ProjectFeaturesPatch(expected_revision=1, scores='on')
        ),
    )
    assert (again.features.viz_projection, again.features.scores, again.revision) == (True, 'on', 2)
