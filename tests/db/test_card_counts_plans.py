"""Plan of the gallery page's card counts when the request shows the test set (pending the wave run:
needs PostgreSQL 18).

With ``include_test`` the page counts each card's items from ``item_state`` instead of the stored
per-photo counts (``test_photo_page_counts.py`` proves the numbers). The lookup is one probe of
``ix_item_state_photo_rank`` per photo of the page, so at library size no statement of the page holds
a sequential scan of ``item_state`` or ``photos``. A project of our own at library size beside a
neighbour of the same size (``seed_plan_world``), the planner left at its defaults;
``OP_CH2_SEED_PROJECT`` runs it over the gate's big project instead.
"""

from __future__ import annotations

import re
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _item_read_support import seed_plan_world, seeded_project, sorted_rows

from src.db.repos.photo_reads import PageFilter, PageSegment, page_statement


pytestmark = pytest.mark.db

LIMIT = 61
SEGMENT = PageSegment(
    kind='photos',
    seg='v',
    select_list='p.photo_key AS k0',
    key_labels='pg.k0',
    keyset_sql='p.photo_key < CAST(:ks0 AS bigint)',
    keyset_params={'ks0': 10**9},
    order_sql='p.photo_key DESC',
    outer_order_sql='pg.k0 DESC',
)


def _pg(sql: str) -> str:
    return re.sub(r'(?<!:):([a-z_]\w*)', r'%(\1)s', sql)


@pytest.fixture(scope='module')
def world(pg: Any) -> Any:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = seeded_project(conn) or seed_plan_world(conn)
        conn.execute('ANALYZE photos')
        yield conn, project


def _plan(conn: Any, project: Any, *, include_test: bool) -> str:
    sql, params = page_statement(
        SEGMENT, PageFilter(), project_id=project, limit=LIMIT, include_test=include_test
    )
    return '\n'.join(r[0] for r in app_explain(conn, 'EXPLAIN ' + _pg(sql), params))


def test_the_counts_of_a_page_with_the_test_set_probe_the_photo_index(world: Any) -> None:
    conn, project = world
    plan = _plan(conn, project, include_test=True)
    assert 'ix_item_state_photo_rank' in plan, plan
    assert 'Seq Scan on item_state' not in plan, plan
    assert 'Seq Scan on photos' not in plan, plan
    assert sorted_rows(plan) <= LIMIT, plan
