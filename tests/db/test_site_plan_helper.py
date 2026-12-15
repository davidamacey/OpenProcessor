"""The arguments of ``_site_plan.explain`` and its siblings, each by the plan text it produces (pending the wave run).

``analyze`` must run the statement, ``settings`` must reach the planner, ``role`` must plan as another role, and a
statement that calls a definer function must carry the plans of its bodies; ``conflict_filtered`` reads the rows
an upsert left unwritten. The seeded-world plan tests use these arguments on the statements of the product.
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import TEXT_OWNER, as_app
from _research_seed import make_project
from _site_plan import conflict_filtered, explain, plan_in, plan_tree, plan_trees


pytestmark = pytest.mark.db

LOOKUP = 'SELECT 1 FROM projects WHERE id = %(id)s'
# a table of the ``txt`` schema, which the text owner reads; it holds no right on ``projects``
TEXT_LOOKUP = 'SELECT 1 FROM txt.item_box_text WHERE item_key = %(key)s'


@pytest.fixture(scope='module')
def world(pg: Any):
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        yield conn, make_project(conn, f'plan-helper-{uuid.uuid4().hex[:6]}')


def test_analyze_runs_the_statement_and_a_plain_explain_does_not(world: Any) -> None:
    conn, project = world
    assert 'actual time=' in explain(conn, LOOKUP, {'id': project}, analyze=True)
    assert 'actual time=' not in explain(conn, LOOKUP, {'id': project})


def test_settings_reach_the_planner(world: Any) -> None:
    conn, project = world
    forced = {'enable_indexscan': 'off', 'enable_indexonlyscan': 'off', 'enable_bitmapscan': 'off'}
    assert 'Seq Scan on projects' in explain(conn, LOOKUP, {'id': project}, settings=forced)


def test_the_plan_is_taken_as_another_role_when_one_is_given(world: Any) -> None:
    conn, project = world
    assert 'Index' in explain(
        conn,
        TEXT_LOOKUP,
        {'key': 1},
        project=project,
        role=TEXT_OWNER,
        settings={'enable_seqscan': 'off'},
    )


def test_the_plans_of_function_bodies_are_the_application_roles_only(world: Any) -> None:
    conn, project = world
    with pytest.raises(AssertionError, match='application role'):
        explain(conn, TEXT_LOOKUP, {'key': 1}, project=project, role=TEXT_OWNER, bodies=True)


def test_plan_in_reads_a_table_made_inside_the_transaction(world: Any) -> None:
    conn, project = world
    with as_app(conn, project) as app:
        app.execute('CREATE TEMP TABLE helper_probe (k int PRIMARY KEY) ON COMMIT DROP')
        plan = plan_in(app, 'SELECT * FROM helper_probe WHERE k = %(k)s', {'k': 1})
    assert 'helper_probe' in plan, plan


def test_plan_trees_runs_each_time_in_one_transaction_and_buffers_are_asked_for(world: Any) -> None:
    conn, project = world
    plans = plan_trees(conn, LOOKUP, {'id': project}, project=project, runs=2, buffers=True)
    assert len(plans) == 2
    assert all('Shared Hit Blocks' in p for p in plans), plans
    assert plan_tree(conn, LOOKUP, {'id': project}, project=project)['Node Type']


def test_conflict_filtered_adds_the_rows_every_node_left_unwritten() -> None:
    plan = {
        'Rows Removed by Conflict Filter': 2,
        'Plans': [{'Rows Removed by Conflict Filter': 3}, {'Node Type': 'Result'}],
    }
    assert conflict_filtered(plan) == 5
    assert conflict_filtered({'Node Type': 'Result'}) == 0
