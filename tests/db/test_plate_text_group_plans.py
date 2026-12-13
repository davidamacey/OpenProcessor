"""Plans of the one-text group reads (needs PostgreSQL 18).

The group list is a keyset on X33 ``ix_box_state_text (project_id, text_fold)``: the rows come out in
folded-text order, so the aggregation is a streaming one and the page ends by ``LIMIT``; the only sort
is the per-group one of ``count(DISTINCT item_key)``, presorted on the folded text. The representatives
of a page are read by the same index (``text_fold = ANY``). The pattern of ``test_region_text_plans.py``.
"""

from __future__ import annotations

import os
import re
import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _plan_seed import library, neighbour
from _research_seed import make_project
from fixtures.seed_cache import Seed, seed_handle

from src.db.repos.plate_text_groups import _COUNT, _PAGE, _REPRESENTATIVES, GROUP_TIERS


pytestmark = pytest.mark.db

SEED_PROJECT = os.environ.get('OP_CH2_SEED_PROJECT', '')


def _seed(conn: psycopg.Connection) -> dict[str, str]:
    project = make_project(conn, f'grpplan-{uuid.uuid4().hex[:8]}')
    library(conn, project)
    other = neighbour(conn)
    for owner in (project, other):
        conn.execute(
            'INSERT INTO box_state (project_id, item_key, box_id, bbox, state, detector, '
            'text_fold, text_tier, detected_at, ordinal) SELECT i.project_id, i.item_key, '
            "'b' || o, '{0.1,0.1,0.2,0.2}'::real[], 'accepted', 'det', "
            "upper(md5((i.item_key / 2)::text || o)), 'partial', now(), o "
            'FROM items i CROSS JOIN generate_series(0, 1) o WHERE i.project_id = %s',
            (owner,),
        )
    conn.execute('ANALYZE')
    return {'project': str(project)}


PG_SEED = Seed(_seed, defer_foreign_keys=('photos', 'items', 'item_state', 'box_state'))


@pytest.fixture(scope='module')
def planner(pg: Any) -> Any:
    """``(connection, project id)``: the gate's harness project, or one of our own at the size a
    library holds, readings of tier partial on every box and another project's rows beside them."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        if SEED_PROJECT:
            row = conn.execute(
                'SELECT id FROM projects WHERE slug = %s', (SEED_PROJECT,)
            ).fetchone()
            assert row, f'OP_CH2_SEED_PROJECT names no project: {SEED_PROJECT}'
            yield conn, row[0]
            return
        yield conn, uuid.UUID(seed_handle(pg, PG_SEED)['project'])


def _plan(conn: Any, statement: Any, params: dict[str, Any]) -> str:
    sql = statement.text
    for name in params:
        sql = sql.replace(f':{name}', f'%({name})s')
    return '\n'.join(r[0] for r in app_explain(conn, 'EXPLAIN ' + sql, params).fetchall())


def test_the_group_page_reads_x33_in_order_and_sorts_only_within_a_group(planner: Any) -> None:
    conn, project = planner
    plan = _plan(
        conn,
        _PAGE,
        {'project': project, 'tiers': list(GROUP_TIERS), 'after': 'A0', 'limit': 101},
    )
    assert 'ix_box_state_text' in plan, plan
    assert 'Seq Scan' not in plan, plan
    # count(DISTINCT item_key) sorts the rows of one group, which the index already hands over in
    # text order (an incremental sort presorted on text_fold); no node sorts the project's boxes
    assert not re.search(r'->\s+Sort\b', plan), plan
    # the row policy's InitPlans make EXPLAIN prefix a column with its alias (``b.text_fold``)
    assert re.search(r'Presorted Key: (b\.)?text_fold\b', plan), plan


def test_the_total_is_bounded_and_reads_x33(planner: Any) -> None:
    conn, project = planner
    plan = _plan(conn, _COUNT, {'project': project, 'tiers': list(GROUP_TIERS), 'cap': 10001})
    assert 'ix_box_state_text' in plan, plan
    assert 'Seq Scan' not in plan, plan


def test_the_representatives_of_a_page_read_x33_by_text(planner: Any) -> None:
    conn, project = planner
    folds = [
        r[0]
        for r in conn.execute(
            'SELECT DISTINCT text_fold FROM box_state WHERE project_id = %s '
            'AND text_fold IS NOT NULL LIMIT 100',
            (project,),
        ).fetchall()
    ]
    plan = _plan(
        conn,
        _REPRESENTATIVES,
        {'project': project, 'folds': folds, 'tiers': list(GROUP_TIERS), 'best': 'confident'},
    )
    assert 'ix_box_state_text' in plan, plan
    assert 'Seq Scan' not in plan, plan
