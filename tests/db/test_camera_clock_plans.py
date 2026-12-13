"""Plans of the statements the camera clocks run (plan 17 section 8, card CQ12; pending the wave run: needs PostgreSQL 18
and the library of ``_library_seed.seed_library``: 100,000 photos beside a neighbour's 40,000, a camera serial on 20 percent
and a model on 90).

Each statement is captured from the repository function that runs it (the SQL the product sends, not a copy), then
explained as the application role under row-level security (``_app_plan.app_explain``). The cameras list is a loose scan of
``ix_photo_capture_camera_digest`` and the count of a body an index-only read of it, so no plan reads the photos of the
library or holds a sequential scan of a large table.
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

from src.db.repos import camera_clocks as repo
from src.db.session import async_session_factory, project_tx
from src.domain import camera_clock as clock


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

LARGE = {'photo_capture', 'photo_state', 'photos'}
DIGEST = 'ix_photo_capture_camera_digest'
CAPPED = 200
"""A page of the cameras list: the plan test reads this many bodies."""


@pytest.fixture(scope='module')
def library(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = seed.seed_library(conn)
        row = conn.execute(
            f'SELECT {clock.DIGEST_SQL}, p.image_id FROM photo_capture c JOIN photos p ON p.photo_key = c.photo_key '
            f'WHERE c.project_id = %s AND ({clock.PRESENT_SQL}) ORDER BY c.photo_key LIMIT 1',
            (project,),
        ).fetchone()
        assert row
        yield conn, project, row[0], row[1]


def _nodes(plan: dict[str, Any]):
    yield plan
    for child in plan.get('Plans', []):
        yield from _nodes(child)


def _problems(conn: Any, name: str, indexes: set[str], statement: str, params: Any) -> list[str]:
    plan = app_explain(conn, 'EXPLAIN (FORMAT JSON) ' + statement, params).fetchone()[0]
    plan = plan if isinstance(plan, list) else json.loads(plan)
    nodes = list(_nodes(plan[0]['Plan']))
    used = {n.get('Index Name') for n in nodes}
    unmet = sorted(i for i in indexes if not any(u in used for u in i.split('|')))
    problems = [f'{name}: the plan does not use {unmet}'] if unmet else []
    problems += [
        f'{name}: sequential scan of {n["Relation Name"]}'
        for n in nodes
        if n['Node Type'] == 'Seq Scan' and n.get('Relation Name') in LARGE
    ]
    return problems


async def test_every_read_names_its_index_and_scans_no_large_table(library) -> None:
    conn, project, digest, image_id = library
    captured: list[tuple[str, str, Any]] = []
    label = {'name': ''}

    def capture(
        _conn: Any, _cursor: Any, statement: str, parameters: Any, _context: Any, _many: Any
    ) -> None:
        if statement.lstrip().upper().startswith(('SELECT', 'WITH')) and not binds_settings(
            statement
        ):
            captured.append((label['name'], statement, parameters))

    key = clock.camera_key_of('SN0', 'Make0', 'Model0') or ''
    reads = [
        ('cameras list', {DIGEST}, lambda s: repo.bodies_after(s, project, '', CAPPED)),
        (
            'cameras list, next page',
            {DIGEST},
            lambda s: repo.bodies_after(s, project, digest, CAPPED),
        ),
        ('body by digest', {DIGEST}, lambda s: repo.body_of(s, project, digest)),
        ('count of a body', {DIGEST}, lambda s: repo.photo_count(s, project, digest)),
        ('photos with their own time', {DIGEST}, lambda s: repo.own_time_count(s, project, digest)),
        ('chunk of a body', {DIGEST}, lambda s: repo.photo_keys_after(s, project, digest, 0, 500)),
        (
            'photo of a pair',
            {'uq_photos_image_id'},
            lambda s: repo.photo_times(s, project, image_id),
        ),
        ('clocks of the library', set(), lambda s: repo.clocks_of_library(s, project)),
        ('clocks of bodies', set(), lambda s: repo.clocks_for_keys(s, project, [key])),
        ('times of a chunk', {'pk_photo_state'}, lambda s: repo.taken_of(s, [1, 2, 3])),
    ]
    event.listen(Engine, 'before_cursor_execute', capture)
    try:
        async with async_session_factory()() as session, project_tx(session, project):
            for name, _indexes, call in reads:
                label['name'] = name
                await call(session)
            label['name'] = ''  # the lock and the writes below are no read of the list
            await repo.lock_clocks(session, project)
            await repo.replace_segments(
                session, project, key, [clock.Segment(None, None, 60)], created_by='plan'
            )
            await repo.replace_segments(session, project, key, [], created_by='plan')
    finally:
        event.remove(Engine, 'before_cursor_execute', capture)
    expected = {name: indexes for name, indexes, _ in reads}
    seen = {name for name, _, _ in captured}
    problems = [f'{name}: no statement was captured' for name in expected if name not in seen]
    for name, statement, parameters in captured:
        if name in expected:
            problems += _problems(conn, name, expected[name], statement, parameters)
    assert problems == []


async def test_the_cameras_list_is_a_loose_scan_that_reads_a_few_buffers(library) -> None:
    """One probe per body: the buffers hit stay far below those of reading the library's 100,000 capture rows."""
    from _app_plan import buffers_touched

    conn, project, _digest, _image = library
    captured: list[tuple[str, Any]] = []

    def capture(
        _conn: Any, _cursor: Any, statement: str, parameters: Any, _context: Any, _many: Any
    ) -> None:
        if statement.lstrip().upper().startswith('WITH RECURSIVE'):
            captured.append((statement, parameters))

    event.listen(Engine, 'before_cursor_execute', capture)
    try:
        async with async_session_factory()() as session, project_tx(session, project):
            await repo.bodies_after(session, project, '', CAPPED)
    finally:
        event.remove(Engine, 'before_cursor_execute', capture)
    [(statement, parameters)] = captured
    explained = app_explain(
        conn, 'EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) ' + statement, parameters
    ).fetchone()[0]
    explained = explained if isinstance(explained, list) else json.loads(explained)
    touched = buffers_touched(explained[0]['Plan'])
    whole = conn.execute(
        'SELECT relpages FROM pg_class WHERE relname = %s', ('photo_capture',)
    ).fetchone()[0]
    assert touched < whole // 4, (touched, whole)
