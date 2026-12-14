"""Plans of the statements of the config store that read deployment-wide tables (pending the wave run: PostgreSQL 18).

``deployment_settings`` and ``deployment_counters`` hold a handful of rows whatever the install, so a planner left
to itself reads them with a sequential scan; their cases read the plan with sequential scans off, which shows the
key each statement has to use (the pattern of ``test_model_residency_plans``). The two per-axis listings read every
project's activation of one axis, so they are planned on a world of 3,000 libraries with six documents each and the
plan must reach the documents and their revisions by primary key, never by a scan of either.
"""

from __future__ import annotations

from typing import Any

import psycopg
import pytest
from _plan_seed import analyse
from _site_plan import assert_plan, plan_of_call
from fixtures.seed_cache import Seed, seed_handle

from src.db.models.config import ACTIVATION_AXES
from src.db.repos import config, config_activations, config_base


pytestmark = pytest.mark.db

PROJECTS = 3_000
AXES = tuple(a for a in ACTIVATION_AXES if a[1] not in ('vlm_endpoint', 'serving_profile'))[:3]
"""Three axes of project documents: a deployment kind (the VLM endpoint) has no project."""
KEY = 'local_vlm_desired'


def _seed(conn: psycopg.Connection) -> dict[str, Any]:
    conn.execute('SET session_replication_role = replica')
    conn.execute(
        "INSERT INTO project_slugs (slug) SELECT 'cfg-' || g FROM generate_series(1, %s) g",
        (PROJECTS,),
    )
    conn.execute(
        'INSERT INTO projects (id, slug, display_name, status, storage_prefix, model_prefix, '
        "mlflow_experiment, created_by) SELECT gen_random_uuid(), 'cfg-' || g, 'cfg-' || g, 'active', "
        "'projects/cfg-' || g, 'cfg-' || g || '__', 'cfg-' || g, 'test' FROM generate_series(1, %s) g",
        (PROJECTS,),
    )
    for n, (_axis, kind) in enumerate(AXES):
        conn.execute(
            'INSERT INTO config_documents (project_id, kind, name, current_revision, updated_by) '
            "SELECT id, %s, 'doc-' || %s, 1, 'test' FROM projects WHERE slug LIKE 'cfg-%%'",
            (kind, n),
        )
    conn.execute(
        'INSERT INTO config_revisions (config_id, revision, body, body_sha256, created_by) '
        "SELECT id, 1, '{}', 'x', 'test' FROM config_documents"
    )
    for axis, kind in AXES:
        conn.execute(
            'INSERT INTO config_activations (project_id, axis, kind, config_id, revision, activated_by) '
            "SELECT project_id, %s, kind, id, 1, 'test' FROM config_documents WHERE kind = %s",
            (axis, kind),
        )
    conn.execute('RESET session_replication_role')
    analyse(conn, 'projects', 'config_documents', 'config_revisions', 'config_activations')
    return {'projects': PROJECTS}


PG_SEED = Seed(_seed)


@pytest.fixture(scope='module')
def planner(pg):
    seed_handle(pg, PG_SEED)
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        yield conn


def test_a_deployment_setting_is_read_and_written_by_its_key(planner) -> None:
    read = plan_of_call(planner, lambda s: config.get_deployment_setting(s, KEY), small=True)
    assert_plan(read, ('pk_deployment_settings',))
    for expected in (None, 1):
        write = plan_of_call(
            planner,
            lambda s, e=expected: config.put_deployment_setting(
                s, key=KEY, value={}, expected_revision=e, by='test'
            ),
            small=True,
            row=(1,),
            tolerate=True,
        )
        assert_plan(write, ('pk_deployment_settings',))


def test_the_epoch_counters_are_bumped_by_their_key(planner) -> None:
    deployment = plan_of_call(planner, lambda s: config_base.bump_epoch(s, None), small=True)
    assert_plan(deployment, ('pk_deployment_counters',))
    ((project,),) = planner.execute('SELECT id FROM projects LIMIT 1').fetchall()
    one = plan_of_call(planner, lambda s: config_base.bump_epoch(s, project), row=(1,))
    assert_plan(one, ('pk_projects|projects_pkey',), never_scanned=('projects',))


def test_the_pinned_bodies_of_an_axis_reach_their_revisions_and_projects_by_key(planner) -> None:
    """Every project's activation of one axis is wanted, so the activations and the documents are read in one pass
    each (no key narrows an axis across projects); the revision of each is read by its primary key, not scanned."""
    plan = plan_of_call(planner, lambda s: config_activations.list_active_bodies(s, AXES[0][0]))
    assert_plan(
        plan,
        ('pk_config_revisions', 'pk_projects|projects_pkey'),
        never_scanned=('config_revisions', 'projects'),
    )
    assert plan.count('Scan on config_activations') == 1, plan


def test_the_axis_state_of_every_project_reads_each_table_in_one_pass(planner) -> None:
    for nth in (0, 1):
        plan = plan_of_call(
            planner, lambda s: config_activations.list_axis_state(s, AXES[0][0]), nth=nth
        )
        assert 'SubPlan' not in plan, plan
        assert plan.count('Scan on') <= 2, plan
