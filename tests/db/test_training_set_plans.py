"""Plans of the training-set reads (pending the wave run: needs PostgreSQL 18).

The settings row is read by its primary key; the detector list reads ``ix_item_state_detector``;
"Left out by you" and its capped count read ``ix_item_state_excluded_reason``; none reads
``item_state`` sequentially. The planner keeps its defaults. When ``OP_CH2_SEED_PROJECT`` names a
project its tables are read as they are (the gate seed holds two detectors and one percent
left-out rows); otherwise the test builds a project of ``PLAN_ROWS`` objects beside another's.
"""

from __future__ import annotations

import os
import uuid
from typing import Any

import _storage_seed as seed
import psycopg
import pytest
from _app_plan import app_explain
from _item_read_support import fill_item_summary, seed_plan_world
from fixtures.seed_cache import Seed, seed_handle
from sqlalchemy import select
from sqlalchemy.dialects import postgresql

from src.db.models.config import ProjectSettings
from src.db.repos import training_set as repo


pytestmark = pytest.mark.db

SEED_PROJECT = os.environ.get('OP_CH2_SEED_PROJECT', '')
CAP = 10_000
LEFT_OUT = "excluded AND excluded_reason = 'left_out_of_training'"


def _seed(conn: psycopg.Connection) -> dict[str, str]:
    project = seed_plan_world(conn)
    # a deployment of settings rows, so the primary key is the cheaper read of one of them
    conn.execute(
        "INSERT INTO project_slugs (slug) SELECT 'bulk-' || g FROM generate_series(1, 5000) g"
    )
    conn.execute(
        'INSERT INTO projects (id, slug, display_name, status, storage_prefix, '
        "model_prefix, mlflow_experiment, created_by) SELECT gen_random_uuid(), 'bulk-' || g, "
        "'bulk-' || g, 'active', 'projects/bulk-' || g, "
        "'bulk-' || g || '__', 'bulk-' || g, 'test' FROM generate_series(1, 5000) g"
    )
    conn.execute(
        "INSERT INTO project_settings (project_id, updated_by) SELECT id, 'test' FROM projects"
    )
    one, two = (
        seed.analyser(conn, name='primary', version='1'),
        seed.analyser(conn, name='primary', version='2'),
    )
    # two versions of one detector split the objects; one in a hundred is left out
    conn.execute(
        'UPDATE item_state SET detector_analyser_id = CASE WHEN item_key %% 2 = 0 THEN %s '
        'ELSE %s END WHERE project_id = %s',
        (one, two, project),
    )
    conn.execute(
        "UPDATE item_state SET excluded = true, excluded_reason = 'left_out_of_training', "
        'class_validated = false WHERE project_id = %s AND item_key %% 100 = 0',
        (project,),
    )
    fill_item_summary(conn, project)
    conn.execute('VACUUM ANALYZE item_state')
    conn.execute('ANALYZE project_settings')
    return {'project': str(project)}


PG_SEED = Seed(
    _seed,
    defer_foreign_keys=('photos', 'items', 'item_state', 'sum_items', 'project_settings'),
)


@pytest.fixture(scope='module')
def planner(pg):
    """``(connection, project id)``: the gate's harness project, or a small world of our own."""
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        if SEED_PROJECT:
            row = conn.execute(
                'SELECT id FROM projects WHERE slug = %s', (SEED_PROJECT,)
            ).fetchone()
            assert row, f'OP_CH2_SEED_PROJECT names no project: {SEED_PROJECT}'
            yield conn, row[0]
            return
        yield conn, uuid.UUID(seed_handle(pg, PG_SEED)['project'])


def explain(conn: Any, sql: str, params: dict[str, Any]) -> str:
    return '\n'.join(r[0] for r in app_explain(conn, 'EXPLAIN ' + sql, params).fetchall())


def test_the_settings_row_is_read_by_its_primary_key(planner) -> None:
    conn, project = planner
    compiled = (
        select(ProjectSettings)
        .where(ProjectSettings.project_id == project)
        .compile(dialect=postgresql.psycopg.dialect())
    )
    plan = explain(conn, str(compiled), compiled.params)
    assert 'project_settings_pkey' in plan or 'pk_project_settings' in plan, plan
    assert 'Seq Scan' not in plan, plan


def test_the_detector_list_reads_the_detector_index_and_no_table_scan(planner) -> None:
    conn, project = planner
    sql = str(repo._DETECTORS).replace(':project_id', '%(project_id)s').replace(':cap', '%(cap)s')
    plan = explain(conn, sql, {'project_id': project, 'cap': CAP})
    assert 'ix_item_state_detector' in plan, plan
    assert 'Seq Scan on item_state' not in plan, plan


def test_the_left_out_list_walks_the_left_out_index_in_order(planner) -> None:
    conn, project = planner
    plan = explain(
        conn,
        f'SELECT * FROM item_state WHERE project_id = %(p)s AND {LEFT_OUT} '
        'ORDER BY updated_at DESC, crop_id DESC LIMIT 50',
        {'p': project},
    )
    assert 'ix_item_state_excluded_reason' in plan, plan
    assert 'Seq Scan on item_state' not in plan, plan
    assert 'Sort' not in plan, plan


def test_the_left_out_count_reads_one_short_range_of_the_left_out_index(planner) -> None:
    conn, project = planner
    plan = explain(
        conn,
        'SELECT count(*) FROM (SELECT 1 FROM item_state WHERE project_id = %(p)s '
        f'AND {LEFT_OUT} LIMIT %(cap)s) t',
        {'p': project, 'cap': CAP + 1},
    )
    assert 'ix_item_state_excluded_reason' in plan, plan
    assert 'Seq Scan on item_state' not in plan, plan
