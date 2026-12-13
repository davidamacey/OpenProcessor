"""Plans of lane L-A1's reads (pending the wave run: needs PostgreSQL 18 and 100,000 photos).

Every statement is the one the code sends, never a copy: the repository's own text or the SQLAlchemy
statement it builds, and the trash list's through ``query.build``. The library is
``_library_organise_seed`` (G0a's shared library: 100,000 photos, 2 percent of them trashed, beside a
neighbour's 200,000, faces on every second photo, 5,000 library operations), the planner keeps its
defaults (ruling 8). The rule: no plan holds a sequential scan of ``photo_state``, and each read
names the index it is written for.
"""

from __future__ import annotations

import datetime as dt
import re
import uuid
from collections.abc import Callable
from typing import Any

import _library_organise_seed as seed
import psycopg
import pytest
from _app_plan import app_explain
from fixtures.seed_cache import Seed, seed_handle
from sqlalchemy.dialects import postgresql

from src.db.queries.library_filter import LibraryScope
from src.db.repos import library_annotations, library_operations, library_trash
from src.domain.library_filter import LibraryFilterSpec
from src.services.library import query


pytestmark = pytest.mark.db

Statement = tuple[Any, dict[str, Any]]
WATERMARK = dt.datetime.now(dt.UTC)


def _psycopg(sql: str) -> str:
    return re.sub(r'(?<!:):(\w+)', r'%(\1)s', sql)


def _sqlalchemy(statement: Any) -> tuple[str, dict[str, Any]]:
    compiled = statement.compile(
        dialect=postgresql.psycopg.dialect(), compile_kwargs={'render_postcompile': True}
    )
    return str(compiled), dict(compiled.params)


def _trash_list(project: Any) -> tuple[str, dict[str, Any]]:
    scope = LibraryScope(project_id=project, location_policy='store')
    built = query.build(
        scope, query.ListSpec(LibraryFilterSpec(visibility='trash'), order='trashed')
    )
    sql, params = built.statement('v', None, 201)
    return _psycopg(sql), params


def _trash_list_after(project: Any) -> tuple[str, dict[str, Any]]:
    scope = LibraryScope(project_id=project, location_policy='store')
    built = query.build(
        scope, query.ListSpec(LibraryFilterSpec(visibility='trash'), order='trashed')
    )
    sql, params = built.statement('v', [WATERMARK, 10**12], 201)
    return _psycopg(sql), params


def _counts(project: Any) -> tuple[str, dict[str, Any]]:
    return _psycopg(str(library_trash._COUNTS)), {'p': project, 'watermark': WATERMARK}


def _expired(project: Any) -> tuple[str, dict[str, Any]]:
    cutoff = WATERMARK - dt.timedelta(days=30)
    return _psycopg(str(library_trash._EXPIRED)), {'p': project, 'cutoff': cutoff}


def _operations(project: Any) -> tuple[str, dict[str, Any]]:
    return _sqlalchemy(library_operations.page_statement(project, None, 51))


def _operations_after(project: Any) -> tuple[str, dict[str, Any]]:
    after = (WATERMARK, project)
    return _sqlalchemy(library_operations.page_statement(project, after, 51))


def _operation_count(project: Any) -> tuple[str, dict[str, Any]]:
    from sqlalchemy import func, select

    from src.db.models.datasets import LabelOperation
    from src.domain.library_operations import LIBRARY_OPERATION_KINDS

    return _sqlalchemy(
        select(func.count()).where(
            LabelOperation.project_id == project, LabelOperation.kind.in_(LIBRARY_OPERATION_KINDS)
        )
    )


def _marks(keys: list[int]) -> Callable[[Any], tuple[str, dict[str, Any]]]:
    return lambda project: _sqlalchemy(library_annotations.marks_statement(project, keys))


# (case, index the plan must use (``a|b``: either), statement of the bound project)
CASES: tuple[tuple[str, str, Callable[[Any], tuple[str, dict[str, Any]]]], ...] = (
    ('trash list', 'ix_photo_state_trashed', _trash_list),
    ('trash list after a cursor', 'ix_photo_state_trashed', _trash_list_after),
    ('trash counts', 'ix_photo_state_trashed', _counts),
    ('trash counts, items', 'ix_items_photo_key', _counts),
    ('trash counts, faces', 'ix_faces_photo_key', _counts),
    ('expiry probe', 'ix_photo_state_trashed', _expired),
    ('operations list', 'ix_label_operations_recent', _operations),
    ('operations list after a cursor', 'ix_label_operations_recent', _operations_after),
    ('operations count', 'ix_label_operations_project_kind', _operation_count),
)  # fmt: skip


def _seed(conn: psycopg.Connection) -> dict[str, Any]:
    project = seed.seed_library_organise(conn)
    keys = [
        r[0]
        for r in conn.execute(
            'SELECT photo_key FROM photo_state WHERE project_id = %s ORDER BY photo_key LIMIT 1000',
            (project,),
        )
    ]
    return {'project': str(project), 'keys': keys}


PG_SEED = Seed(_seed, defer_foreign_keys=('faces',))


@pytest.fixture(scope='module')
def planner(pg):
    """``(connection, project, photo keys)`` of the library of 100,000 photos."""
    handle = seed_handle(pg, PG_SEED)
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        yield conn, uuid.UUID(handle['project']), handle['keys']


def explain(conn: Any, sql: str, params: dict[str, Any]) -> str:
    return '\n'.join(r[0] for r in app_explain(conn, 'EXPLAIN ' + sql, params).fetchall())


@pytest.mark.parametrize(('case', 'index', 'make'), CASES, ids=[c[0] for c in CASES])
def test_each_read_uses_its_index_and_never_scans_photo_state(
    planner, case: str, index: str, make: Any
) -> None:
    conn, project, _keys = planner
    sql, params = make(project)
    plan = explain(conn, sql, params)
    assert any(name in plan for name in index.split('|')), f'{case}: {index} is not used:\n{plan}'
    assert 'Seq Scan on photo_state' not in plan, plan
    assert 'Seq Scan on items' not in plan, plan
    assert 'Seq Scan on faces' not in plan, plan


def test_the_trash_list_walks_the_trash_index_with_no_full_sort(planner) -> None:
    conn, project, _keys = planner
    sql, params = _trash_list(project)
    plan = explain(conn, sql, params)
    assert not re.search(r'(?<!Incremental )Sort  ', plan), plan


def test_a_dry_run_chunk_reads_the_marks_by_the_primary_key(planner) -> None:
    conn, project, keys = planner
    sql, params = _marks(keys)(project)
    plan = explain(conn, sql, params)
    assert 'pk_photo_state' in plan, plan
    assert 'Seq Scan on photo_state' not in plan, plan


def test_the_operations_count_is_answered_from_the_index_alone(planner) -> None:
    conn, project, _keys = planner
    sql, params = _operation_count(project)
    plan = explain(conn, sql, params)
    assert 'Index Only Scan using ix_label_operations_project_kind' in plan, plan
    assert 'Seq Scan on label_operations' not in plan, plan
