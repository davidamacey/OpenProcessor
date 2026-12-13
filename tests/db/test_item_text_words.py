"""The ``item_text`` filter against a real PostgreSQL (pending the wave run: needs PostgreSQL 18).

A line written by ``replace_item_lines`` is found through the filter's own path: ``resolve_scope``
probes ``txt.word_items`` (X25), ``item_filter_sql`` builds the clause and the statement reads
``items`` under the project's policy. The per-item test (``txt.line_text_has``) is run on the same
rows, so both routes of the clause give the same answer. Plans: the probe body on
``ix_item_line_text_trgm`` and the per-item test by item key, with no sequential scan.
"""

from __future__ import annotations

import os
import uuid
from dataclasses import replace
from typing import Any

import psycopg
import pytest
import pytest_asyncio
from _app_plan import TEXT_OWNER, app_explain
from _plan_seed import library, neighbour
from _research_seed import make_project
from _storage_seed import analyser, item, photo
from fixtures.seed_cache import Seed, seed_handle
from sqlalchemy import text

from src.db.engine import dispose_engines
from src.db.queries.item_filter import item_filter_sql
from src.db.repos.item_reads import resolve_scope
from src.db.repos.text_search import replace_item_lines
from src.db.session import async_session_factory, project_tx
from src.domain.item_filter import ItemFilter


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

SEED_PROJECT = os.environ.get('OP_CH2_SEED_PROJECT', '')


def _line(words: str) -> dict[str, Any]:
    return {'text': words, 'box_norm': [0.1, 0.1, 0.5, 0.2], 'confidence': 0.9}


@pytest_asyncio.fixture
async def repo_env(pg_env: Any) -> Any:
    yield pg_env
    await dispose_engines()


@pytest.fixture
def two_projects(pg_env: Any) -> dict[str, tuple[uuid.UUID, int, int]]:
    """Two projects, one item each: ``(project, item_key, reader analyser)``."""
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        reader = analyser(conn, kind='text_reader', name='ocr')
        out = {}
        for tag in ('a', 'b'):
            project = make_project(conn, f'itw-{tag}-{uuid.uuid4().hex[:6]}')
            out[tag] = (
                project,
                item(conn, project, photo(conn, project, f'p-{tag}'), f'i-{tag}'),
                reader,
            )
        return out


async def _write(who: tuple[uuid.UUID, int, int], *lines: str) -> None:
    project, item_key, reader = who
    async with async_session_factory()() as session, project_tx(session, project):
        await replace_item_lines(session, project, reader, {item_key: [_line(t) for t in lines]})


async def _found(project: uuid.UUID, q: str, *, per_item: bool = False) -> list[int]:
    """The item keys ``item_text=q`` names; ``per_item`` drops the probe's keys so the clause is the
    per-item test."""
    f = ItemFilter(item_text=q)
    async with async_session_factory()() as session, project_tx(session, project):
        scope = await resolve_scope(session, project, f)
        if per_item:
            scope = replace(scope, item_words_keys=None)
        sql = item_filter_sql(f, scope)
        rows = await session.execute(
            text(f'SELECT s.item_key FROM items s WHERE {sql.where} ORDER BY 1'),  # nosec B608  the clause binds its values
            sql.params,
        )
        return list(rows.scalars())


@pytest.mark.asyncio
@pytest.mark.parametrize('per_item', [False, True], ids=['probe_keys', 'per_item_test'])
async def test_every_word_of_the_query_is_the_start_of_a_stored_word(
    repo_env: Any, two_projects: Any, per_item: bool
) -> None:
    mine = two_projects['a']
    await _write(mine, 'Smith Motors', '42-17')
    assert await _found(mine[0], 'smith motors', per_item=per_item) == [mine[1]]
    assert await _found(mine[0], 'SMI MOT 42', per_item=per_item) == [mine[1]]
    assert await _found(mine[0], 'smith ghost', per_item=per_item) == []
    assert await _found(mine[0], 'otors', per_item=per_item) == []


@pytest.mark.asyncio
@pytest.mark.parametrize('per_item', [False, True], ids=['probe_keys', 'per_item_test'])
async def test_a_short_word_is_found_by_the_per_item_test(
    repo_env: Any, two_projects: Any, per_item: bool
) -> None:
    mine = two_projects['a']
    await _write(mine, 'ab 7')
    assert await _found(mine[0], 'a', per_item=per_item) == [mine[1]]
    assert await _found(mine[0], 'ab 7', per_item=per_item) == [mine[1]]
    assert await _found(mine[0], 'b', per_item=per_item) == []


@pytest.mark.asyncio
async def test_case_does_not_matter_in_the_query_or_in_the_text(
    repo_env: Any, two_projects: Any
) -> None:
    mine = two_projects['a']
    await _write(mine, 'sMiTh mOtOrS')
    for q in ('smith', 'SMITH', 'SmItH'):
        assert await _found(mine[0], q) == [mine[1]], q
        assert await _found(mine[0], q, per_item=True) == [mine[1]], q


@pytest.mark.asyncio
@pytest.mark.parametrize('per_item', [False, True], ids=['probe_keys', 'per_item_test'])
async def test_a_projects_words_never_match_another_project(
    repo_env: Any, two_projects: Any, per_item: bool
) -> None:
    mine, other = two_projects['a'], two_projects['b']
    await _write(mine, 'Smith Motors')
    assert await _found(other[0], 'smith', per_item=per_item) == []
    await _write(other, 'Smithson')
    assert await _found(mine[0], 'smith', per_item=per_item) == [mine[1]]
    assert await _found(other[0], 'smith', per_item=per_item) == [other[1]]


@pytest.mark.asyncio
async def test_a_new_read_replaces_the_words_and_an_empty_read_removes_them(
    repo_env: Any, two_projects: Any
) -> None:
    mine = two_projects['a']
    await _write(mine, 'Smith')
    await _write(mine, 'Jones')
    assert await _found(mine[0], 'smith') == []
    assert await _found(mine[0], 'jones') == [mine[1]]
    await _write(mine)
    assert await _found(mine[0], 'jones') == []


def _seed(conn: psycopg.Connection) -> dict[str, str]:
    project = make_project(conn, f'itwplan-{uuid.uuid4().hex[:8]}')
    library(conn, project)
    other = neighbour(conn)
    for owner in (project, other):
        conn.execute(
            'INSERT INTO txt.item_line_text (item_key, project_id, words) SELECT item_key, '
            "project_id, upper(substr(md5(item_key::text), 1, 8)) || ' ' || "
            "upper(substr(md5(item_key::text || 'x'), 1, 6)) FROM items WHERE project_id = %s",
            (owner,),
        )
    conn.execute('ANALYZE')
    return {'project': str(project)}


PG_SEED = Seed(_seed, defer_foreign_keys=('photos', 'items', 'item_state', 'txt.item_line_text'))


@pytest.fixture(scope='module')
def planner(pg: Any) -> Any:
    """``(connection, project id)``: the gate's harness project, or one of our own at the size a
    library holds (``_plan_seed``), another project's rows beside it, no planner option set."""
    if SEED_PROJECT:
        with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
            row = conn.execute(
                'SELECT id FROM projects WHERE slug = %s', (SEED_PROJECT,)
            ).fetchone()
            assert row, f'OP_CH2_SEED_PROJECT names no project: {SEED_PROJECT}'
            yield conn, row[0]
        return
    handle = seed_handle(pg, PG_SEED)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        yield conn, uuid.UUID(handle['project'])


def _plan(conn: Any, sql: str, params: dict[str, Any]) -> str:
    # the bodies of the ``txt`` definer functions run as the schema's owner
    rows = app_explain(conn, 'EXPLAIN ' + sql, params, role=TEXT_OWNER).fetchall()
    return '\n'.join(r[0] for r in rows)


def test_the_word_probe_reads_x25(planner: Any) -> None:
    """The body of ``txt.word_items``: the longest word as a ``LIKE`` on the trigram index."""
    conn, project = planner
    plan = _plan(
        conn,
        'SELECT t.item_key FROM txt.item_line_text AS t WHERE t.project_id = %(p)s '
        "AND t.words LIKE '%%' || %(w)s || '%%' "
        'AND NOT EXISTS (SELECT 1 FROM unnest(%(ws)s::text[]) AS u(w) '
        "WHERE strpos(' ' || t.words, ' ' || u.w) = 0) LIMIT 10001",
        {'p': project, 'w': 'SMITH', 'ws': ['SMITH', 'MOT']},
    )
    assert 'ix_item_line_text_trgm' in plan, plan
    assert 'Seq Scan' not in plan, plan


def test_the_per_item_test_reads_one_row_by_item_key(planner: Any) -> None:
    """The body of ``txt.line_text_has``: one copy row by its key, never a scan."""
    conn, project = planner
    plan = _plan(
        conn,
        'SELECT 1 FROM txt.item_line_text AS t WHERE t.item_key = %(k)s AND t.project_id = %(p)s',
        {'k': 1, 'p': project},
    )
    assert 'Index' in plan, plan
    assert 'Seq Scan' not in plan, plan
