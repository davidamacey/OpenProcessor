"""Plans of the folder tree and the folder list (lane L-FT; pending the wave run: needs PostgreSQL 18).

Statements are the ones the code sends: ``library_folders.CHILD_NAMES`` (F1, one level by a loose index
scan), ``library_folders.CHILD_COUNTS`` (F2, the counts of a page of folders) and the timeline page
``query.build`` compiles for a ``folder`` filter (F3). Every plan runs as the application role under
row-level security (``_app_plan.app_explain``) with the planner on its defaults, on a library whose keys are
the folder shapes below, beside a neighbour twice its size.

The library holds ``OP_FT_ROWS`` photos (100,000 by default; the gate sets 500,000): 40 percent in
``src/big/`` (20 subfolders), fifty photos spread over the whole library in ``src/small/``, the rest in 100
folders of 50 subfolders. At 500,000 photos that is the 200,000-photo folder and the 50-photo folder of the
card. F1 and F2 must use ``ix_photos_storage_key_c`` (F2 index-only: PostgreSQL 18, 11.9 index-only scans),
F3 must use an index in both shapes: the key index for the small folder, the timeline index for the big one.
No plan scans ``photos`` or ``photo_state`` in sequence.
"""

from __future__ import annotations

import os
import re
import uuid
from typing import Any

import _library_seed as seed
import psycopg
import pytest
from _app_plan import app_explain
from _plan_seed import library, photos_only
from _research_seed import make_project
from fixtures.seed_cache import Seed, seed_handle

from src.db.queries.library_filter import LibraryScope, capped_count_sql
from src.db.queries.library_filter.folders import prefix_end
from src.db.repos import library_folders as reads
from src.domain.library_filter import LibraryFilterSpec
from src.domain.list_totals import TOTAL_CAP
from src.services.library import query


pytestmark = pytest.mark.db

DEFAULT_ROWS = 100_000
ROWS = int(os.environ.get('OP_FT_ROWS', str(DEFAULT_ROWS)))
SMALL = 50
LARGE = ('photos', 'photo_state')
INDEX = 'ix_photos_storage_key_c'

_KEYS = (
    'UPDATE photos p SET storage_key = CASE '
    "WHEN q.n %% %(step)s = 0 THEN 'src/small/' || q.n || '.jpg' "
    "WHEN q.n %% 5 < 2 THEN 'src/big/s' || (q.n %% 20) || '/' || q.n || '.jpg' "
    "ELSE 'src/y' || (q.n %% 100) || '/d' || (q.n %% 50) || '/' || q.n || '.jpg' END "
    'FROM (SELECT photo_key, row_number() OVER (ORDER BY photo_key) AS n FROM photos '
    'WHERE project_id = %(p)s) q WHERE p.photo_key = q.photo_key'
)


_NEIGHBOUR_STATE = (
    'INSERT INTO photo_state (photo_key, project_id, taken_local, time_source, revision, updated_at) '
    "SELECT photo_key, project_id, TIMESTAMP '2019-01-01' + photo_key * interval '3 minutes', 'exif', 1, now() "
    'FROM photos WHERE project_id = %(p)s'
)
"""The neighbour's photos have a state as well: a table that held only this library's rows would be read
whole by the cheapest plan, which is that library's rows and no one else's."""


def _psycopg(sql: str) -> str:
    return re.sub(r'(?<!:):(\w+)', r'%(\1)s', sql)


def _load(conn: psycopg.Connection, rows: int) -> uuid.UUID:
    with seed.unchecked_loading(conn):
        project = make_project(conn, f'ft-{uuid.uuid4().hex[:8]}')
        library(conn, project, rows)
        seed.library_state(conn, project, rows)
        other = seed.neighbour(conn)
        photos_only(conn, other, rows * 2)
        conn.execute(_NEIGHBOUR_STATE, {'p': other})
        conn.execute(_KEYS, {'p': project, 'step': rows // SMALL})
    seed.vacuum(conn, 'photos', 'photo_state')
    return project


def _seed(conn: psycopg.Connection) -> dict[str, str]:
    return {'project': str(_load(conn, DEFAULT_ROWS))}


PG_SEED = Seed(_seed)


@pytest.fixture(scope='module')
def planner(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        if ROWS == DEFAULT_ROWS:
            yield conn, uuid.UUID(seed_handle(pg, PG_SEED)['project'])
        else:  # a size the gate asks for is built in place, not cached
            yield conn, _load(conn, ROWS)


def _plan(conn: Any, project: Any, sql: str, params: dict[str, Any]) -> str:
    rows = app_explain(conn, 'EXPLAIN ' + _psycopg(sql), params, project=project).fetchall()
    return '\n'.join(r[0] for r in rows)


def _names(base: str, after: str | None = None) -> dict[str, Any]:
    return {
        'cut': len(base) + 1,
        'low': base if after is None else base + after + reads.AFTER_SLASH,
        'high': prefix_end(base),
        'base': base,
        'after_slash': reads.AFTER_SLASH,
        'limit': 501,
    }


def _no_sequential_scan(plan: str) -> None:
    for table in LARGE:
        assert f'Seq Scan on {table}' not in plan, plan
        assert f'Parallel Seq Scan on {table}' not in plan, plan


@pytest.mark.parametrize('base', ['src/', 'src/big/', 'src/y7/'])
def test_f1_one_level_walks_the_byte_order_index_per_child(planner, base: str) -> None:
    conn, project = planner
    plan = _plan(conn, project, str(reads.CHILD_NAMES), {**_names(base), 'project': project})
    assert f'using {INDEX}' in plan, plan
    assert 'Seq Scan' not in plan, plan
    assert 'CTE Scan' in plan or 'Recursive Union' in plan, plan


def test_f1_a_later_page_starts_at_the_first_key_above_the_named_folder(planner) -> None:
    conn, project = planner
    params = {**_names('src/', 'big'), 'project': project}
    plan = _plan(conn, project, str(reads.CHILD_NAMES), params)
    assert f'using {INDEX}' in plan, plan
    _no_sequential_scan(plan)


def test_f2_counts_a_page_of_folders_index_only_on_the_byte_order_index(planner) -> None:
    conn, project = planner
    ranges = [(f, prefix_end(f)) for f in ('src/big/', 'src/small/', 'src/y3/')]
    params = {
        'project': project,
        'lows': [low for low, _ in ranges],
        'highs': [high for _, high in ranges],
        'cap_plus': TOTAL_CAP + 1,
    }
    plan = _plan(conn, project, str(reads.CHILD_COUNTS), params)
    assert f'Index Only Scan using {INDEX}' in plan, plan
    _no_sequential_scan(plan)


def _page(project: Any, folder: str) -> tuple[str, dict[str, Any]]:
    scope = LibraryScope(project_id=project, location_policy='store')
    built = query.build(scope, query.ListSpec(LibraryFilterSpec(folder=folder)))
    return built.statement('v', None, 100)


def test_f3_a_small_folder_is_read_from_the_byte_order_index(planner) -> None:
    conn, project = planner
    sql, params = _page(project, 'src/small/')
    plan = _plan(conn, project, sql, params)
    assert INDEX in plan, plan
    _no_sequential_scan(plan)


def test_f3_a_large_folder_is_read_from_an_index_and_never_in_sequence(planner) -> None:
    conn, project = planner
    sql, params = _page(project, 'src/big/')
    plan = _plan(conn, project, sql, params)
    assert 'ix_photo_state_taken' in plan or INDEX in plan, plan
    _no_sequential_scan(plan)


def test_f3_the_count_of_a_folder_stops_at_the_cap_on_an_index(planner) -> None:
    conn, project = planner
    scope = LibraryScope(project_id=project, location_policy='store')
    built = query.build(scope, query.ListSpec(LibraryFilterSpec(folder='src/big/')))
    sql = capped_count_sql(built.where, cap_param='cap_plus', joins=built.joins)
    plan = _plan(conn, project, sql, {**built.params, 'cap_plus': TOTAL_CAP + 1})
    assert 'ix_photo_state_taken' in plan or INDEX in plan, plan
    _no_sequential_scan(plan)
