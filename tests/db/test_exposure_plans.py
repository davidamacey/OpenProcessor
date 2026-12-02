"""Plans of the exposure statements (pending the wave run: needs PostgreSQL 18 and a library of 100,000 photos).

X1 (the upsert of ``mark_shown`` and ``mark_opened``) is arbitrated by the primary key of ``photo_exposure``.
X2 (``unseen_candidates``) walks ``ix_photo_state_taken`` once per year and probes the primary key of
``photo_exposure`` for each candidate, with no sequential scan of ``photo_state`` at the seeded scale; its rows
hold no photo shown or opened since the cutoff and spread over the years.
"""

from __future__ import annotations

import datetime as dt
import json
from typing import Any

import _library_query_seed as seed
import psycopg
import pytest
from _app_plan import app_explain, binds_settings
from sqlalchemy import event
from sqlalchemy.engine import Engine
from test_memory_plans import _check

from src.config.project_context import bind_project
from src.db.queries.library_filter.visibility import visibility_clause
from src.db.repos import photo_exposure as repo
from src.db.session import async_session_factory, project_tx
from src.services.library.memories.eligibility import eligibility
from src.services.projects.records import record_from_row
from src.services.projects.store import get_row


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

NOW = dt.datetime(2026, 11, 27, 12, 0, tzinfo=dt.UTC)
CUTOFF = NOW - dt.timedelta(days=365)
BEFORE = dt.datetime.fromisoformat('2025-01-01T00:00:00')
PER_YEAR = 10
YEARS = 7
ARBITER = 'pk_photo_exposure'


@pytest.fixture(scope='module')
def library(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = seed.seed_library_query(conn)
        with seed.seed.unchecked_loading(conn):
            # every third photo was opened lately, every seventh shown long ago: those two groups differ
            conn.execute(
                'INSERT INTO photo_exposure (photo_key, project_id, last_opened_at, opened_count, '
                'last_shown_at, shown_count) '
                'SELECT photo_key, project_id, '
                'CASE WHEN photo_key %% 3 = 0 THEN %s END, (photo_key %% 3 = 0)::int, '
                'CASE WHEN photo_key %% 7 = 0 THEN %s END, (photo_key %% 7 = 0)::int '
                'FROM photos WHERE project_id = %s AND (photo_key %% 3 = 0 OR photo_key %% 7 = 0)',
                (NOW - dt.timedelta(days=3), NOW - dt.timedelta(days=900), project),
            )
        seed.seed.vacuum(conn, 'photo_exposure')
        yield conn, project


def _arbiters(conn: Any, statement: str, params: Any) -> list[str]:
    plan = app_explain(conn, 'EXPLAIN (FORMAT JSON) ' + statement, params).fetchone()[0]
    plan = plan if isinstance(plan, list) else json.loads(plan)
    return list(plan[0]['Plan'].get('Conflict Arbiter Indexes', []))


async def test_the_exposure_statements_name_their_index_and_scan_no_large_table(library) -> None:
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
        keys = [
            r[0]
            for r in conn.execute(
                'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT 200',
                (project,),
            ).fetchall()
        ]
        async with async_session_factory()() as session, project_tx(session, project):
            await step('mark shown', ARBITER, repo.mark_shown(session, project, keys, NOW))
            await step('mark opened', ARBITER, repo.mark_opened(session, project, keys, NOW))
            await step(
                'unseen candidates',
                'ix_photo_state_taken',
                repo.unseen_candidates(
                    session, project, BEFORE, CUTOFF, e.where, e.params, PER_YEAR, YEARS
                ),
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
            arbiters = _arbiters(conn, statement, parameters)
            if expected[name] not in arbiters:
                problems.append(f'{name}: the arbiter is {arbiters}, not {expected[name]}')
        else:
            problems += _check(conn, name, expected[name], statement, parameters)
            plan = app_explain(conn, 'EXPLAIN (FORMAT JSON) ' + statement, parameters).fetchone()[0]
            text = json.dumps(plan)
            if f'"Index Name": "{ARBITER}"' not in text:
                problems.append(f'{name}: the plan does not probe {ARBITER}')
    assert not problems, '\n'.join(problems)


async def test_unseen_candidates_hold_nothing_recent_and_spread_over_the_years(library) -> None:
    conn, project = library
    async with async_session_factory()() as session, project_tx(session, project):
        found = await repo.unseen_candidates(
            session, project, BEFORE, CUTOFF, [visibility_clause('default')], {}, PER_YEAR, YEARS
        )
    assert found
    assert len(found) <= PER_YEAR * YEARS
    rows = conn.execute(
        'SELECT s.photo_key, extract(year FROM s.taken_local)::int, x.last_opened_at '
        'FROM photo_state s LEFT JOIN photo_exposure x ON x.photo_key = s.photo_key '
        'WHERE s.photo_key = ANY(%s)',
        (found,),
    ).fetchall()
    assert not [r for r in rows if r[2] is not None and r[2] >= CUTOFF]
    years = {r[1] for r in rows}
    assert len(years) > 1
    assert all(y < 2025 for y in years)
    assert max(sum(1 for r in rows if r[1] == y) for y in years) <= PER_YEAR
