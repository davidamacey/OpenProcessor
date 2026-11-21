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

import _storage_seed as seed
import psycopg
import pytest
from _research_seed import make_project

from src.db.queries.item_filter.boxes import box_text_predicate
from src.db.queries.item_filter.scope import Binder
from src.domain.region_text import BoxTextQuery, distance1_variants, trigram_threshold


pytestmark = pytest.mark.db

SEED_PROJECT = os.environ.get('OP_CH2_SEED_PROJECT', '')


@pytest.fixture(scope='module')
def planner(pg: Any) -> Any:
    """``(connection, project id)``: the gate's harness project, or an empty one of our own with
    ``enable_seqscan = off`` so a plan that can use an index must."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        if SEED_PROJECT:
            row = conn.execute(
                'SELECT id FROM projects WHERE slug = %s', (SEED_PROJECT,)
            ).fetchone()
            assert row, f'OP_CH2_SEED_PROJECT names no project: {SEED_PROJECT}'
            yield conn, row[0]
            return
        project = make_project(conn, f'txtplan-{uuid.uuid4().hex[:8]}')
        # an empty table gives every index on project_id the same cost, so the planner may take any
        # of them: read the plans over boxes whose texts are all different, as stored ones are
        items = [
            seed.item(conn, project, seed.photo(conn, project, f'p{n}'), f'i{n}')
            for n in range(250)
        ]
        conn.execute(
            'INSERT INTO box_state (project_id, item_key, box_id, bbox, state, detector, text_fold, '
            "ordinal) SELECT %s, i, 'b' || n, '{0.1,0.1,0.2,0.2}'::real[], 'accepted', "
            "'det' || (n %% 3), md5(i::text || n::text), 0 "
            'FROM unnest(%s::bigint[]) AS i, generate_series(1, 20) AS n',
            (project, items),
        )
        conn.execute('ANALYZE box_state')
        conn.execute('SET enable_seqscan = off')
        yield conn, project


def _plan(conn: Any, sql: str, params: dict[str, Any]) -> str:
    rows = conn.execute('EXPLAIN ' + sql, params).fetchall()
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
