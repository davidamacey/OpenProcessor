"""Plans of the project totals (pending the wave run: needs PostgreSQL 18).

The three statements of ``project_totals`` read the summary base tables by their primary keys and
the small delta queue by its own, and never ``item_state`` (15b P3). The project is seeded by
``seed_plan_world`` at library size beside another project's rows of the same size, with the
summaries for photos and region state and a few unfolded deltas; ``ANALYZE`` runs and no planner
option is set. With ``OP_CH2_SEED_PROJECT`` the gate's project is read as it is.
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _item_read_support import seed_plan_world, seeded_project
from fixtures.seed_cache import Seed, seed_handle
from sqlalchemy.dialects import postgresql

from src.db.repos import project_counts as repo


pytestmark = pytest.mark.db


def _seed(conn: psycopg.Connection) -> dict[str, str]:
    project = seed_plan_world(conn)
    # a deployment of 300 more projects with the summary rows a library gives each
    conn.execute(
        "INSERT INTO project_slugs (slug) SELECT 'bulk-' || g FROM generate_series(1, 300) g"
    )
    conn.execute(
        'INSERT INTO projects (id, slug, display_name, status, storage_prefix, '
        "model_prefix, mlflow_experiment, created_by) SELECT gen_random_uuid(), 'bulk-' || g, "
        "'bulk-' || g, 'active', 'projects/bulk-' || g, "
        "'bulk-' || g || '__', 'bulk-' || g, 'test' FROM generate_series(1, 300) g"
    )
    conn.execute(
        'INSERT INTO sum_items (project_id, source, class_id, class_source, label_source, '
        "class_validated, excluded, holdout, n) SELECT p.id, 'camera', c, 'vlm', 'vlm', v, "
        'false, false, 10 FROM projects p, generate_series(0, 99) c, (VALUES (true), (false)) '
        "x(v) WHERE p.slug LIKE 'bulk-%%'"
    )
    conn.execute(
        'INSERT INTO sum_photos (project_id, source, located, n) SELECT p.id, s, l, 10 '
        "FROM projects p, (VALUES ('camera'), ('upload'), ('import')) a(s), "
        "(VALUES (true), (false)) b(l) WHERE p.slug LIKE 'bulk-%%' OR p.id = %s",
        (project,),
    )
    conn.execute(
        'INSERT INTO sum_region (project_id, class_id, region_status, region_validated, '
        "region_verifier, n) SELECT p.id, c, s, v, '', 5 FROM projects p, "
        'generate_series(0, 39) c, '
        "(VALUES ('pending_detection'), ('pending_verification'), ('accepted')) a(s), "
        "(VALUES (true), (false)) b(v) WHERE p.slug LIKE 'bulk-%%' OR p.id = %s",
        (project,),
    )
    for kind in (1, 3, 5):
        conn.execute(
            'INSERT INTO sum_deltas (project_id, kind, source, class_id, class_source, '
            'label_source, class_validated, excluded, holdout, region_status, '
            'region_validated, region_verifier, located, n) SELECT %s, %s, '
            "'camera', 0, '', '', false, false, false, 'pending_detection', false, '', "
            'false, 1 FROM generate_series(1, 50)',
            (project, kind),
        )
    conn.execute('ANALYZE')
    return {'project': str(project)}


PG_SEED = Seed(
    _seed,
    defer_foreign_keys=(
        'photos',
        'items',
        'item_state',
        'projects',
        'sum_items',
        'sum_photos',
        'sum_region',
        'sum_deltas',
    ),
)


@pytest.fixture(scope='module')
def planner(pg: Any) -> Any:
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = seeded_project(conn)
        if project is None:
            project = uuid.UUID(seed_handle(pg, PG_SEED)['project'])
        yield conn, project


def _plan(conn: Any, statement: Any, project: uuid.UUID) -> str:
    compiled = statement.compile(dialect=postgresql.psycopg.dialect())
    params = {'ids': [project], 'statuses': repo.QUEUE_STATUSES}
    wanted = {k: v for k, v in params.items() if f'%({k})s' in str(compiled)}
    return '\n'.join(r[0] for r in app_explain(conn, 'EXPLAIN ' + str(compiled), wanted).fetchall())


@pytest.mark.parametrize(
    ('statement', 'base'),
    [
        (repo.ITEMS_SQL, 'sum_items'),
        (repo.PHOTOS_SQL, 'sum_photos'),
        (repo.REGION_SQL, 'sum_region'),
    ],
    ids=['items', 'photos', 'region'],
)
def test_a_total_reads_its_summary_by_primary_key(planner: Any, statement: Any, base: str) -> None:
    conn, project = planner
    plan = _plan(conn, statement, project)
    assert f'pk_{base}' in plan, plan
    assert 'item_state' not in plan, plan
    assert f'Seq Scan on {base}' not in plan, plan
