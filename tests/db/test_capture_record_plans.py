"""Plans of the source backfill's reads on the record (pending the wave run: needs PostgreSQL 18).

The capture walk pages the ``capture_parser`` work list (``photos_needing``) and reads the page's
storage keys (``load_photos``); the location purge pages a project's photo keys
(``photo_page_statement``) and locks the page's located capture rows
(``located_captures_statement``). Each names its index and holds no sequential scan. Following
``test_state_plans.py``: against ``OP_CH2_SEED_PROJECT`` when it names a project, else a project
of our own at the size a library holds (``_plan_seed``), no planner option set.
"""

from __future__ import annotations

import os
import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _plan_seed import (
    NEIGHBOUR_PHOTOS,
    captures,
    detections_and_results,
    ledger,
    library,
    neighbour,
)
from _research_seed import make_project
from fixtures.seed_cache import Seed, seed_handle
from sqlalchemy import select
from sqlalchemy.dialects import postgresql

from src.db.models.photos import Photo
from src.db.repos import analysers
from src.db.repos.photos import located_captures_statement, photo_page_statement
from src.db.repos.upserts import any_of


pytestmark = pytest.mark.db

SEED_PROJECT = os.environ.get('OP_CH2_SEED_PROJECT', '')


def _seed(conn: psycopg.Connection) -> dict[str, str]:
    project = make_project(conn, f'cap-{uuid.uuid4().hex[:8]}')
    library(conn, project)
    det = detections_and_results(conn, project)
    captures(conn, project, det)
    ledger(conn, project, det, 'capture_parser')
    neighbour(conn, results=True, photos=NEIGHBOUR_PHOTOS)
    # a library the autovacuum has visited: its visibility map is set, so a read of the key
    # columns alone is an index-only scan (without it the heap fetches make the project index
    # and the table's own key cost about the same and the planner may take either)
    conn.execute('VACUUM (ANALYZE)')
    return {'project': str(project)}


PG_SEED = Seed(
    _seed,
    defer_foreign_keys=(
        'photos',
        'items',
        'item_state',
        'detections',
        'item_region_results',
        'photo_capture',
        'analysis_ledger',
    ),
)


@pytest.fixture(scope='module')
def planner(pg):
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


def _explain(conn: Any, statement: Any) -> str:
    compiled = statement.compile(dialect=postgresql.psycopg.dialect())
    plan = app_explain(conn, 'EXPLAIN ' + str(compiled), compiled.params)
    return '\n'.join(r[0] for r in plan.fetchall())


LARGE = ('photos', 'photo_capture', 'analysis_ledger', 'items', 'item_state')
"""The tables that hold a row per photo or item."""


def _assert_indexed(plan: str, *indexes: str) -> None:
    assert any(i in plan for i in indexes), plan
    for table in LARGE:
        assert f'Seq Scan on {table}' not in plan, plan


def test_the_capture_work_list_pages_photos_by_the_project_key_index(planner) -> None:
    conn, project = planner
    params = {'kind': 'capture_parser', 'project': project, 'after': 0, 'analyser': 1, 'n': 200}
    plan = _explain(
        conn,
        analysers._WORK_LIST.bindparams(**params),  # the statement under test
    )
    _assert_indexed(plan, 'ix_photos_project_photo')


def test_a_page_of_storage_keys_is_read_by_the_photo_primary_key(planner) -> None:
    conn, project = planner
    statement = select(Photo).where(Photo.project_id == project, any_of(Photo.photo_key, [1, 2]))
    # photo_key is unique across projects, so a page of keys is a handful of rows on either index: the
    # project index checks the project in the index, pk_photos filters it on the rows it fetched. The
    # planner takes the cheaper of the two (the primary key on a library of a million photos).
    _assert_indexed(_explain(conn, statement), 'pk_photos', 'ix_photos_project_photo')


def test_the_purge_pages_photo_keys_by_the_project_key_index(planner) -> None:
    conn, project = planner
    _assert_indexed(
        _explain(conn, photo_page_statement(project, 0, 1000)), 'ix_photos_project_photo'
    )


def test_the_purge_locks_located_capture_rows_by_their_primary_key(planner) -> None:
    conn, _project = planner
    _assert_indexed(_explain(conn, located_captures_statement([1, 2, 3])), 'pk_photo_capture')
