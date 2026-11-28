"""Plans of chapter 9's library statements (pending the wave run: needs PostgreSQL 18 and a seeded library).

Every statement is the one the builder compiles (``query.build``), never a copy, and is explained as the
application role (``_app_plan``). When ``OP_CH2_SEED_PROJECT`` names a project the plans are read against it
(the gate fills it with 500,000 photos); otherwise ``_library_query_seed`` builds a library of 100,000.
"""

from __future__ import annotations

import os
import re
from typing import Any

import _library_query_seed as seed
import psycopg
import pytest
from _app_plan import app_explain

from src.db.queries.library_filter import LibraryScope
from src.domain.library_filter import LibraryFilterSpec
from src.services.library import query


pytestmark = pytest.mark.db

SEED_PROJECT = os.environ.get('OP_CH2_SEED_PROJECT', '')


def _psycopg(sql: str) -> str:
    return re.sub(r'(?<!:):(\w+)', r'%(\1)s', sql)


@pytest.fixture(scope='module')
def planner(pg):
    """``(connection, project)``: the harness project of the gate, or a library of our own."""
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        if SEED_PROJECT:
            row = conn.execute(
                'SELECT id FROM projects WHERE slug = %s', (SEED_PROJECT,)
            ).fetchone()
            assert row, f'OP_CH2_SEED_PROJECT names no project: {SEED_PROJECT}'
            project = row[0]
        else:
            project = seed.seed_library_query(conn)
        yield conn, project


def _explain(conn: Any, sql: str, params: dict[str, Any]) -> str:
    plan = app_explain(conn, 'EXPLAIN ' + _psycopg(sql), params)
    return '\n'.join(r[0] for r in plan.fetchall())


def test_a_size_range_walks_the_timeline_index_and_probes_photos_by_key(planner) -> None:
    conn, project = planner
    scope = LibraryScope(project_id=project, location_policy='store')
    built = query.build(
        scope, query.ListSpec(LibraryFilterSpec(size_min_bytes=1_000_000, size_max_bytes=4_000_000))
    )
    sql, params = built.statement('v', None, 201)
    plan = _explain(conn, sql, params)
    assert 'ix_photo_state_taken' in plan, plan
    assert 'Seq Scan on photo_state' not in plan, plan
    assert 'Seq Scan on photos' not in plan, plan
    assert re.search(r'photos_pkey|pk_photos', plan), plan
