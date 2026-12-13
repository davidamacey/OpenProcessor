"""Plans of the box-text reads (pending the wave run: needs PostgreSQL 18).

The equality forms (exact, fuzzy over a closed alphabet, the trigram form after its keep step) are
``box_text_predicate`` on X33 ``ix_box_state_text``; the trigram candidates are the body of
``txt.fuzzy_items`` on X7 ``ix_item_box_text_trgm``, and their folds are read back from ``box_state``
by ``uq_box_state_item_box``. The pattern and the seed-project switch of ``test_state_plans.py``.
"""

from __future__ import annotations

import os
import re
import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import APP_ROLE, TEXT_OWNER, app_explain
from _plan_seed import library, neighbour
from _research_seed import make_project
from fixtures.seed_cache import Seed, seed_handle

from src.db.queries.item_filter.boxes import box_text_predicate
from src.db.queries.item_filter.scope import Binder
from src.db.repos import region_text_reread as reread
from src.domain.region_text import BoxTextQuery, distance1_variants, trigram_threshold


pytestmark = pytest.mark.db

SEED_PROJECT = os.environ.get('OP_CH2_SEED_PROJECT', '')


def _seed(conn: psycopg.Connection) -> dict[str, str]:
    project = make_project(conn, f'txtplan-{uuid.uuid4().hex[:8]}')
    library(conn, project)
    other = neighbour(conn)
    # two boxes an item, every text different, as stored ones are; the fragment copy of each item
    # holds the texts of its boxes, so the project's rows and another's sit in both tables
    for owner in (project, other):
        conn.execute(
            'INSERT INTO box_state (project_id, item_key, box_id, bbox, state, detector, '
            "text_fold, ordinal) SELECT i.project_id, i.item_key, 'b' || o, "
            "'{0.1,0.1,0.2,0.2}'::real[], 'accepted', 'det' || (i.item_key %% 3), "
            'upper(md5(i.item_key::text || o)), o FROM items i CROSS JOIN generate_series(0, 1) o '
            'WHERE i.project_id = %s',
            (owner,),
        )
        conn.execute(
            'INSERT INTO txt.item_box_text (item_key, project_id, folds) SELECT item_key, '
            'project_id, upper(substr(md5(item_key::text), 1, 8)) || upper(substr(md5(item_key::text '
            "|| 'x'), 1, 8)) FROM items WHERE project_id = %s",
            (owner,),
        )
    conn.execute('ANALYZE')
    return {'project': str(project)}


PG_SEED = Seed(
    _seed, defer_foreign_keys=('photos', 'items', 'item_state', 'box_state', 'item_box_text')
)


@pytest.fixture(scope='module')
def planner(pg: Any) -> Any:
    """``(connection, project id)``: the gate's harness project, or one of our own at the size a
    library holds (``_plan_seed``), another project's rows beside it, no planner option set."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        if SEED_PROJECT:
            row = conn.execute(
                'SELECT id FROM projects WHERE slug = %s', (SEED_PROJECT,)
            ).fetchone()
            assert row, f'OP_CH2_SEED_PROJECT names no project: {SEED_PROJECT}'
            yield conn, row[0]
            return
        yield conn, uuid.UUID(seed_handle(pg, PG_SEED)['project'])


def _plan(conn: Any, sql: str, params: dict[str, Any], *, role: str = APP_ROLE) -> str:
    rows = app_explain(conn, 'EXPLAIN ' + sql, params, role=role).fetchall()
    return '\n'.join(r[0] for r in rows)


def _psycopg(sql: str, params: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    for name in params:
        sql = sql.replace(f':{name}', f'%({name})s')
    return sql, params


@pytest.mark.parametrize(
    'q',
    [
        BoxTextQuery(folds=('AB12CD',)),
        BoxTextQuery(folds=tuple(distance1_variants('AB12CD', frozenset('AB12CDXYZ')) or [])),
    ],
    ids=['exact', 'variant_list'],
)
def test_the_equality_forms_use_x33(planner: Any, q: BoxTextQuery) -> None:
    conn, project = planner
    b = Binder()
    where = box_text_predicate(q, b)
    sql, params = _psycopg(
        f'SELECT b.item_key FROM box_state b WHERE b.project_id = :p AND {where}',
        {**b.params, 'p': project},
    )
    plan = _plan(conn, sql, params)
    assert 'ix_box_state_text' in plan, plan
    assert 'Seq Scan' not in plan, plan


def test_the_trigram_candidates_use_x7(planner: Any) -> None:
    conn, project = planner
    key = 'AB12CD'
    conn.execute(f'SET pg_trgm.word_similarity_threshold = {trigram_threshold(key)}')
    plan = _plan(
        conn,
        'SELECT t.item_key FROM txt.item_box_text AS t '
        'WHERE t.project_id = %(p)s AND %(k)s OPERATOR(public.<%%) t.folds LIMIT 10001',
        {'p': project, 'k': key},
        role=TEXT_OWNER,  # the body of a ``txt`` definer function runs as the schema's owner
    )
    assert 'ix_item_box_text_trgm' in plan, plan
    assert 'Seq Scan' not in plan, plan


def test_the_candidate_folds_are_read_by_item_key(planner: Any) -> None:
    conn, project = planner
    keys = [
        r[0]
        for r in conn.execute(
            'SELECT item_key FROM box_state WHERE project_id = %s LIMIT 3', (project,)
        ).fetchall()
    ]
    plan = _plan(
        conn,
        'SELECT DISTINCT b.text_fold FROM box_state b WHERE b.project_id = %(p)s '
        'AND b.item_key = ANY(%(k)s) AND b.text_fold IS NOT NULL',
        {'p': project, 'k': keys},
    )
    # the keys are an index condition of whichever box_state index the planner takes (the unique
    # (item_key, box_id) or, by skip scan, a (project_id, state, item_key) one), never a filter
    assert re.search(r'Index Cond:.*item_key = ANY', plan), plan
    assert 'Seq Scan' not in plan, plan


def test_the_reread_page_is_a_key_range_of_items_and_an_index_read_of_their_boxes(
    planner: Any,
) -> None:
    """``readable_boxes_page``: items by the ``item_state`` key, the photo and the accepted-box
    probe by primary and unique keys, then the boxes of the page by ``uq_box_state_item_box``."""
    conn, project = planner
    sql, params = _psycopg(
        reread.ITEMS_SQL.format(extra=''), {'flt_project': project, 'after': 0, 'n': 200}
    )
    plan = _plan(conn, sql, params)
    assert 'Seq Scan' not in plan, plan
    keys = [
        r[0]
        for r in conn.execute(
            'SELECT item_key FROM item_state WHERE project_id = %s ORDER BY item_key LIMIT 200',
            (project,),
        ).fetchall()
    ]
    sql, params = _psycopg(reread.BOXES_SQL, {'keys': keys})
    boxes = _plan(conn, sql, params)
    assert re.search(r'Index Cond:.*item_key = ANY', boxes), boxes
    assert 'Seq Scan' not in boxes, boxes
