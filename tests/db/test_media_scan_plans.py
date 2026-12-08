"""Plans of the statements the media pass runs to tell a file it has stored from a new one (pending the
wave run: needs PostgreSQL 18 and a library of about 100,000 photos).

A listing of a source folder is checked against the database in pages of 500 files (``LISTING_PAGE``), so
a pass over a library costs one set of these reads per page and never reads a file's content for a file
the database holds. Each statement is captured from the code that runs it, then explained as the owner
role with the planner at its defaults: the videos by ``uq_library_videos_content_key``, the orphans by
``uq_orphan_files_storage_key``, the photos of the members by ``ix_photos_storage_key`` and their member
rows by the primary key of ``photo_files`` (``photo_key`` leads). No plan holds a sequential scan of a
large table.
"""

from __future__ import annotations

import json
from typing import Any

import _library_seed as seed
import psycopg
import pytest
from _app_plan import app_explain, binds_settings
from sqlalchemy import event
from sqlalchemy.engine import Engine

from src.db.repos import library_files, library_videos
from src.db.session import async_session_factory, project_tx


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

LARGE = {'photos', 'photo_files', 'orphan_files', 'library_videos'}
ORPHANS = 20_000


@pytest.fixture(scope='module')
def library(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = seed.seed_library(conn)
        conn.execute(
            'INSERT INTO orphan_files (project_id, role, storage_key, size_bytes) '
            "SELECT %s, 'recipe', 'orphan/' || n || '.AAE', 10 FROM generate_series(1, %s) n",
            (project, ORPHANS),
        )
        conn.execute('VACUUM ANALYZE orphan_files')
        keys = [
            r[0]
            for r in conn.execute(
                'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT 500',
                (project,),
            )
        ]
        yield conn, project, keys


def _nodes(plan: dict[str, Any]):
    yield plan
    for child in plan.get('Plans', []):
        yield from _nodes(child)


def _check(conn: Any, name: str, index: str, statement: str, params: Any) -> list[str]:
    plan = app_explain(conn, 'EXPLAIN (FORMAT JSON) ' + statement, params).fetchone()[0]
    plan = plan if isinstance(plan, list) else json.loads(plan)
    nodes = list(_nodes(plan[0]['Plan']))
    problems = []
    if index not in {n.get('Index Name') for n in nodes}:
        problems.append(f'{name}: the plan does not use {index}')
    problems += [
        f'{name}: sequential scan of {n["Relation Name"]}'
        for n in nodes
        if n['Node Type'] == 'Seq Scan' and n.get('Relation Name') in LARGE
    ]
    return problems


async def test_every_statement_of_a_page_names_its_index_and_scans_no_large_table(library) -> None:
    conn, project, keys = library
    captured: list[tuple[str, str, Any]] = []
    label = {'name': ''}

    def capture(
        _conn: Any, _cursor: Any, statement: str, parameters: Any, _context: Any, _many: Any
    ) -> None:
        if statement.lstrip().upper().startswith('SELECT') and not binds_settings(statement):
            captured.append((label['name'], statement, parameters))

    expected = {
        'videos of a page': 'uq_library_videos_content_key',
        'orphans of a page': 'uq_orphan_files_storage_key',
        'members of the photos of a page': 'pk_photo_files',
    }
    page = [f'side/{n}' for n in range(1, 501)]
    event.listen(Engine, 'before_cursor_execute', capture)
    try:
        async with async_session_factory()() as session, project_tx(session, project):
            label['name'] = 'videos of a page'
            await library_videos.known_videos(session, project, page)
            label['name'] = 'orphans of a page'
            await library_files.orphan_sizes(session, project, page)
            label['name'] = 'members of the photos of a page'
            await library_files.member_sizes(session, keys, page)
    finally:
        event.remove(Engine, 'before_cursor_execute', capture)

    seen = {name for name, _, _ in captured}
    problems = [f'{name}: no statement was captured' for name in expected if name not in seen]
    for name, statement, parameters in captured:
        if name in expected:
            problems += _check(conn, name, expected[name], statement, parameters)
    assert problems == [], problems
