"""Plans of the count of the plate text in the fragment copy, ``txt.box_text_count`` (pending the wave run: needs
PostgreSQL 18).

A library of 100,000 photos with one reading each in ``txt.item_box_text``, a neighbour project beside it and a
project with no reading at all. Each statement is explained as the application role under row-level security with
the body of the definer function planned too (``app_plan_with_bodies``): a count of the items of a chunk is a
probe of the copy's primary key, and the question of the periodic check (any row of a project, capped at one) never
reads the whole table of a project that holds none.
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import as_app
from _plan_seed import library, neighbour
from _research_seed import make_project
from _site_plan import explain
from fixtures.seed_cache import Seed, seed_handle


pytestmark = pytest.mark.db


def _seed(conn: psycopg.Connection) -> dict[str, str]:
    project = make_project(conn, f'txtcount-{uuid.uuid4().hex[:8]}')
    library(conn, project)
    other = neighbour(conn)
    for owner in (project, other):
        conn.execute(
            'INSERT INTO txt.item_box_text (item_key, project_id, folds, del_keys) '
            "SELECT i.item_key, i.project_id, upper(substr(md5(i.item_key::text), 1, 8)), '{}' "
            'FROM items i WHERE i.project_id = %s',
            (owner,),
        )
    conn.execute('ANALYZE txt.item_box_text')
    empty = make_project(conn, f'txtempty-{uuid.uuid4().hex[:8]}')
    library(conn, empty, 1000)
    return {'project': str(project), 'empty': str(empty)}


PG_SEED = Seed(_seed, defer_foreign_keys=('photos', 'items', 'item_state', 'txt.item_box_text'))


@pytest.fixture(scope='module')
def planner(pg: Any) -> Any:
    """``(connection, library, empty project, item keys of 1,000 photos)``."""
    handle = seed_handle(pg, PG_SEED)
    project = uuid.UUID(handle['project'])
    empty = uuid.UUID(handle['empty'])
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        conn.execute('SET jit = off')
        keys = [
            r[0]
            for r in conn.execute(
                'SELECT item_key FROM items WHERE project_id = %s ORDER BY item_key LIMIT 1000',
                (project,),
            )
        ]
        yield conn, project, empty, keys


def test_the_count_of_a_chunks_items_probes_the_copys_primary_key(planner: Any) -> None:
    conn, project, _empty, keys = planner
    plan = explain(
        conn,
        'SELECT txt.box_text_count(%(keys)s::bigint[], 100000)',
        {'keys': keys},
        project=project,
        bodies=True,
    )
    assert 'item_box_text_pkey' in plan, plan
    assert 'Seq Scan on item_box_text' not in plan, plan


def test_the_question_of_the_check_stops_at_one_row(planner: Any) -> None:
    conn, project, _empty, _keys = planner
    plan = explain(
        conn, 'SELECT txt.box_text_count(NULL::bigint[], 1)', {}, project=project, bodies=True
    )
    assert 'Limit' in plan, plan


def test_the_question_of_the_check_does_not_read_the_table_for_a_project_with_no_row(
    planner: Any,
) -> None:
    conn, _project, empty, _keys = planner
    plan = explain(
        conn, 'SELECT txt.box_text_count(NULL::bigint[], 1)', {}, project=empty, bodies=True
    )
    assert 'Seq Scan on item_box_text' not in plan, plan
    assert 'ix_item_box_text' in plan, plan


def test_the_count_answers_the_bound_projects_rows_only_and_is_capped(planner: Any) -> None:
    conn, project, empty, keys = planner
    with as_app(conn, project) as app:
        assert app.execute(
            'SELECT txt.box_text_count(%s::bigint[], 100000)', (keys,)
        ).fetchone() == (1000,)
        assert app.execute('SELECT txt.box_text_count(%s::bigint[], 10)', (keys,)).fetchone() == (
            10,
        )
        assert app.execute('SELECT txt.box_text_count(NULL::bigint[], 1)').fetchone() == (1,)
        assert app.execute('SELECT txt.box_text_count(%s::bigint[], 100000)', ([],)).fetchone() == (
            0,
        )
    with as_app(conn, empty) as app:
        assert app.execute('SELECT txt.box_text_count(NULL::bigint[], 1)').fetchone() == (0,)
        # another project's keys are not this project's rows
        assert app.execute(
            'SELECT txt.box_text_count(%s::bigint[], 100000)', (keys,)
        ).fetchone() == (0,)


def test_a_bound_that_is_out_of_range_is_refused(planner: Any) -> None:
    conn, project, _empty, _keys = planner
    for cap in (0, 100001):
        with as_app(conn, project) as app, pytest.raises(psycopg.errors.InvalidParameterValue):
            app.execute('SELECT txt.box_text_count(NULL::bigint[], %s)', (cap,))
