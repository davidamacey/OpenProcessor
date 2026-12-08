"""Plans of the featured photos' statements (pending the wave run: needs PostgreSQL 18 and a library of
100,000 photos with a year of featured days).

Every statement of ``featured_reads`` is captured from the code that runs it, then explained as the owner
role with the planner at its defaults: the plan must name the index of the statement and hold no sequential
scan of a large table. The candidate read walks ``ix_photo_state_taken`` from the newest photo of an earlier
year and stops at its bound; the 90-day read, the day's read and the write use the primary key of
``featured_log``.
"""

from __future__ import annotations

import datetime as dt
import json
import uuid
from typing import Any

import _library_query_seed as seed
import psycopg
import pytest
from _app_plan import app_explain, binds_settings
from sqlalchemy import event
from sqlalchemy.engine import Engine
from test_memory_plans import LARGE, _check

from src.config.project_context import bind_project
from src.db.repos import featured_reads as reads
from src.db.session import async_session_factory, project_tx
from src.services.library.memories.eligibility import eligibility
from src.services.projects.records import record_from_row
from src.services.projects.store import get_row


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

DAYS = 400
PER_DAY = 6
TODAY = dt.date(2026, 6, 4)
LIMIT = 1_500
ARBITER = 'pk_featured_log'


@pytest.fixture(scope='module')
def library(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = seed.seed_library_query(conn)
        with seed.seed.unchecked_loading(conn):
            conn.execute(
                'INSERT INTO featured_log (project_id, featured_on, photo_key) '
                "SELECT p.project_id, DATE '2025-01-01' + (row_number() OVER (ORDER BY p.photo_key) "
                '/ %s)::int, p.photo_key FROM photos p WHERE p.project_id = %s '
                'ORDER BY p.photo_key LIMIT %s',
                (PER_DAY, project, DAYS * PER_DAY),
            )
        seed.seed.vacuum(conn, 'featured_log')
        yield conn, project


def _insert_arbiters(conn: Any, statement: str, params: Any) -> list[str]:
    plan = app_explain(conn, 'EXPLAIN (FORMAT JSON) ' + statement, params).fetchone()[0]
    plan = plan if isinstance(plan, list) else json.loads(plan)
    return list(plan[0]['Plan'].get('Conflict Arbiter Indexes', []))


async def test_every_featured_statement_names_its_index_and_scans_no_large_table(library) -> None:
    conn, project = library
    captured: list[tuple[str, str, Any]] = []
    label = {'name': ''}

    def capture(
        _conn: Any, _cursor: Any, statement: str, parameters: Any, _context: Any, _many: Any
    ) -> None:
        verb = statement.lstrip().upper().split(' ', 1)[0]
        if label['name'] and verb in ('SELECT', 'INSERT') and not binds_settings(statement):
            captured.append((label['name'], statement, parameters))

    expected: dict[str, str] = {}

    async def step(name: str, index: str, call: Any) -> Any:
        label['name'] = name
        expected[name] = index
        try:
            return await call
        finally:
            label['name'] = ''

    event.listen(Engine, 'before_cursor_execute', capture)
    try:
        ((slug,),) = conn.execute('SELECT slug FROM projects WHERE id = %s', (project,)).fetchall()
        with bind_project(record_from_row(await get_row(slug))):
            async with async_session_factory()() as session:
                e = await eligibility(session, project)
        before = dt.datetime.combine(dt.date(TODAY.year, 1, 1), dt.time.min)
        first_photos = [
            r[0]
            for r in conn.execute(
                'SELECT photo_key FROM featured_log WHERE project_id = %s '
                'ORDER BY featured_on, photo_key LIMIT %s',
                (project, PER_DAY),
            ).fetchall()
        ]
        async with async_session_factory()() as session, project_tx(session, project):
            await step(
                'candidate photos',
                'ix_photo_state_taken',
                reads.candidate_photos(session, project, before, e.where, e.params, LIMIT),
            )
            await step(
                'recent photos',
                ARBITER,
                reads.recent_photos(session, project, TODAY - dt.timedelta(days=90), TODAY),
            )
            await step('photos of a day', ARBITER, reads.photos_of_day(session, project, TODAY))
            # the first day of the fixture: its rows exist, so the statement adds nothing
            await step(
                'add picks',
                ARBITER,
                reads.add_picks(session, project, dt.date(2025, 1, 1), first_photos),
            )
    finally:
        event.remove(Engine, 'before_cursor_execute', capture)

    problems = [
        f'{name}: no statement was captured'
        for name in expected
        if name not in {c[0] for c in captured}
    ]
    for name, statement, parameters in captured:
        if name not in expected:
            continue
        if statement.lstrip().upper().startswith('INSERT'):
            arbiters = _insert_arbiters(conn, statement, parameters)
            if expected[name] not in arbiters:
                problems.append(f'{name}: the arbiter is {arbiters}, not {expected[name]}')
        else:
            problems += _check(conn, name, expected[name], statement, parameters)
    assert not problems, '\n'.join(problems)
    assert 'featured_log' not in LARGE  # a year of picks, six a day: small, read by its key


async def test_a_featured_read_never_returns_another_projects_rows(library) -> None:
    _conn, project = library
    first, last = dt.date(2025, 1, 1), dt.date(2030, 1, 1)
    async with async_session_factory()() as session, project_tx(session, project):
        mine = await reads.recent_photos(session, project, first, last)
        other = await reads.recent_photos(session, uuid.uuid4(), first, last)
    assert mine
    assert other == set()
