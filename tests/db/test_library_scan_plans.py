"""Plans of the statements the source scan runs (pending the wave run: needs PostgreSQL 18 and a
library of about 100,000 photos).

Each statement is captured from the code that runs it (the SQL the product sends, not a copy), then
explained as the owner role with the planner at its defaults. The stored keys of a root are read by
keyset on ``photo_key`` through ``ix_photos_project_photo`` with the key prefix as a filter and then by
primary key; the repoint finds a photo by ``uq_photos_sha256`` and writes it by primary key; no plan
holds a sequential scan of ``photos``.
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

from src.db.repos import library_files, photos
from src.db.session import async_session_factory, project_tx


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]


@pytest.fixture(scope='module')
def library(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = seed.seed_library(conn)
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
    if not set(index.split('|')) & {n.get('Index Name') for n in nodes}:
        problems.append(f'{name}: the plan does not use {index}')
    problems += [
        f'{name}: sequential scan of {n["Relation Name"]}'
        for n in nodes
        if n['Node Type'] == 'Seq Scan' and n.get('Relation Name') == 'photos'
    ]
    return problems


async def test_every_statement_names_its_index_and_never_scans_photos(library) -> None:
    conn, project, keys = library
    captured: list[tuple[str, str, Any]] = []
    label = {'name': ''}

    def capture(
        _conn: Any, _cursor: Any, statement: str, parameters: Any, _context: Any, _many: Any
    ) -> None:
        head = statement.lstrip().upper()
        if head.startswith(('SELECT', 'UPDATE')) and not binds_settings(statement):
            captured.append((label['name'], statement, parameters))

    def sha(i: int) -> bytes:
        return bytes([i]) * 32

    expected = {
        'stored keys of a root, by keyset': 'ix_photos_project_photo',
        'stored photos, by primary key': 'pk_photos',
        'a photo by its content': 'uq_photos_sha256',
        'the repoint': 'pk_photos|ix_photos_storage_key',
        'the keys a repoint left': 'ix_photos_storage_key',
        'a state change': 'pk_photos',
    }
    event.listen(Engine, 'before_cursor_execute', capture)
    try:
        async with async_session_factory()() as session, project_tx(session, project):
            label['name'] = 'stored keys of a root, by keyset'
            await library_files.photos_after(
                session, project, keys[10], key_prefix='k/1', limit=500
            )
            label['name'] = 'stored photos, by primary key'
            await photos.load_photos(session, project, keys)
            label['name'] = 'a photo by its content'
            await photos.photos_by_sha256(session, project, [sha(i) for i in range(1, 200)])
            label['name'] = 'the repoint'
            await photos.repoint_photos(
                session,
                project,
                [
                    photos.Repoint(k, f'source/k/none{k}', f'source/k/new{k}', '/x/none', '/x/new')
                    for k in keys
                ],
            )
            label['name'] = 'the keys a repoint left'
            await photos.keys_still_held(session, project, [f'source/k/none{k}' for k in keys])
            label['name'] = 'a state change'
            await photos.set_source_state(session, project, keys, 'present')
    finally:
        event.remove(Engine, 'before_cursor_execute', capture)

    problems: list[str] = []
    seen = {name for name, _, _ in captured}
    problems += [f'{name}: no statement was captured' for name in expected if name not in seen]
    for name, statement, parameters in captured:
        if name in expected:
            problems += _check(conn, name, expected[name], statement, parameters)
    assert problems == [], problems
