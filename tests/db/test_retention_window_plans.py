"""Plans of the retention deletes that rank by a window instead of ``OFFSET`` (pending the wave run: needs PostgreSQL 18).

``near_dup.prune_runs_statement`` and ``records.prune_group_statement`` pick the rows past the newest ``keep`` of
a group by ``row_number() OVER (...)``. Run as the application role under row-level security (``_app_plan``),
against a project of 2,000 rows beside other projects' 20,000: each plan must read the project's rows by an
index, hold no sequential scan of the table, no OFFSET and no JIT section.
"""

from __future__ import annotations

import json
import uuid

import psycopg
import pytest
from _research_seed import make_profile, make_project
from _site_plan import Statement, compiled, plan_nodes

from src.db.models.datasets import LabelOperation
from src.db.repos.near_dup import prune_runs_statement
from src.db.repos.records import prune_group_statement


pytestmark = pytest.mark.db

MINE = 2_000
OTHERS = 20_000


@pytest.fixture(scope='module')
def seeded(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = make_project(conn, f'retain-{uuid.uuid4().hex[:8]}')
        other = make_project(conn, f'retain-nb-{uuid.uuid4().hex[:8]}')
        config, revision = make_profile(conn, project, 'near_dup_profile')
        other_config, other_revision = make_profile(conn, other, 'near_dup_profile')
        for owner, cfg, rev, n in (
            (project, config, revision, MINE),
            (other, other_config, other_revision, OTHERS),
        ):
            conn.execute(
                'INSERT INTO near_dup_runs (project_id, level, mode, status, params, space, '
                'algorithm_version, profile_config_id, profile_revision, started_at, finished_at) '
                "SELECT %(p)s, 'item', 'full', 'superseded', '{}'::jsonb, 'crop', 'v1', %(c)s, %(r)s, "
                "now() - g * interval '1 minute', now() FROM generate_series(1, %(n)s) g",
                {'p': owner, 'c': cfg, 'r': rev, 'n': n},
            )
            conn.execute(
                'INSERT INTO label_operations (project_id, kind, status, params, created_by) '
                "SELECT %(p)s, 'class_set', 'written', '{}'::jsonb, 'person' FROM generate_series(1, %(n)s)",
                {'p': owner, 'n': n},
            )
        conn.execute('ANALYZE near_dup_runs')
        conn.execute('ANALYZE label_operations')
        yield conn, project


@pytest.mark.parametrize(
    ('relation', 'build'),
    [
        ('near_dup_runs', lambda project: prune_runs_statement(project, 'item', 3)),
        (
            'label_operations',
            lambda project: prune_group_statement(
                project, keep=500, group=LabelOperation.created_by == 'person'
            ),
        ),
    ],
)
def test_the_retention_delete_ranks_the_projects_rows_by_index_without_offset(
    seeded, relation, build
) -> None:
    conn, project = seeded
    # ``plan_nodes`` explains as the application role, which refuses a plan with a JIT section
    nodes = plan_nodes(conn, Statement(*compiled(build(project))), project)
    scans = [
        n for n in nodes if n.get('Relation Name') == relation and n['Node Type'] != 'ModifyTable'
    ]
    assert scans, nodes
    assert any(n['Node Type'] == 'WindowAgg' for n in nodes), nodes
    for node in scans:
        assert node['Node Type'] != 'Seq Scan', nodes
    assert 'OFFSET' not in json.dumps(nodes).upper(), nodes
