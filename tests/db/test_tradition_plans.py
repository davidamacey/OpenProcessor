"""Plans of the tradition memory's statements (pending the wave run: needs PostgreSQL 18).

T1 (``series_page``) and T2 (``occurrences``) of ``src/db/repos/library_tradition_reads.py`` are the statements
the code sends, bound the way psycopg takes them; each must use ``ix_calendar_events_instances`` and hold no
sequential scan of ``calendar_events``, for a library of 3,000 series of 10 occurrences beside a neighbour of
the same size. The count of the photos in the windows of a series is the one statement of
``calendar_albums.counts_sql`` over the eligibility conjuncts; it walks ``ix_photo_state_taken`` once per window.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import uuid
from typing import Any

import _library_query_seed as seed
import psycopg
import pytest
from _app_plan import app_explain
from _plan_seed import analyse
from _research_seed import make_project
from _site_plan import nodes as plan_tree
from fixtures.seed_cache import Seed, seed_handle

from src.db.repos import calendar_albums, library_tradition_reads as repo
from src.db.session import async_session_factory, project_tx
from src.domain.calendar_matching import SKIPPED_TYPES


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

SERIES = 3_000
OCCURRENCES = 10
SOURCES = 200
INDEX = 'ix_calendar_events_instances'


def _sql(statement: Any) -> str:
    """A ``text()`` statement with its ``:name`` placeholders as psycopg's ``%(name)s``."""
    return re.sub(r'(?<!:):([a-z_][a-z_0-9]*)', r'%(\1)s', str(statement))


def _load(conn: Any, project: uuid.UUID) -> None:
    p = {'p': project, 'series': SERIES, 'per': OCCURRENCES, 'sources': SOURCES}
    conn.execute(
        'INSERT INTO calendar_accounts (project_id, provider, display_name, status) '
        "VALUES (%(p)s, 'ics_file', 'a', 'active')",
        p,
    )
    conn.execute(
        'INSERT INTO calendar_sources (project_id, account_key, external_id, title, time_zone, enabled) '
        'SELECT %(p)s, (SELECT min(account_key) FROM calendar_accounts WHERE project_id = %(p)s), '
        "'c-' || g, 't', 'UTC', g %% 20 <> 0 FROM generate_series(1, %(sources)s) g",
        p,
    )
    conn.execute(
        'INSERT INTO calendar_events (project_id, source_key, external_id, recurring_event_id, summary, '
        'start_date, end_date, time_zone, event_type, status, visibility, updated_at) '
        'SELECT %(p)s, (SELECT min(source_key) FROM calendar_sources WHERE project_id = %(p)s) '
        "+ s %% %(sources)s, 's-' || s || '@' || o, 's-' || s, 'x', "
        "DATE '2010-08-10' + o * 365, DATE '2010-08-13' + o * 365, 'UTC', 'default', 'confirmed', "
        "'default', now() FROM generate_series(1, %(series)s) s, generate_series(0, %(per)s - 1) o",
        p,
    )


def _seed(conn: psycopg.Connection) -> dict[str, str]:
    """The two series calendars and, in the same database, the library the window counts read (the
    tables are disjoint, so neither changes the other's plan)."""
    project = make_project(conn, f'trad-{uuid.uuid4().hex[:8]}')
    other = make_project(conn, f'trad-{uuid.uuid4().hex[:8]}')
    conn.execute('SET session_replication_role = replica')
    _load(conn, project)
    _load(conn, other)
    conn.execute('RESET session_replication_role')
    analyse(conn, 'calendar_events', 'calendar_sources')
    conn.execute('VACUUM calendar_events')
    return {'calendar': str(project), 'library': str(seed.seed_library_query(conn))}


PG_SEED = Seed(_seed)


@pytest.fixture(scope='module')
def calendar(pg):
    handle = seed_handle(pg, PG_SEED)
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        yield conn, uuid.UUID(handle['calendar'])


def _plan(conn: Any, statement: str, params: dict[str, Any]) -> list[dict[str, Any]]:
    plan = app_explain(conn, 'EXPLAIN (FORMAT JSON) ' + statement, params).fetchone()[0]
    plan = plan if isinstance(plan, list) else json.loads(plan)
    return plan_tree(plan[0]['Plan'])


def _problems(name: str, nodes: list[dict[str, Any]]) -> list[str]:
    used = {n.get('Index Name') for n in nodes}
    found = (
        []
        if INDEX in used
        else [f'{name}: the plan does not use {INDEX} (it used {sorted(map(str, used))})']
    )
    return found + [
        f'{name}: sequential scan of {n["Relation Name"]}'
        for n in nodes
        if n['Node Type'] == 'Seq Scan' and n.get('Relation Name') == 'calendar_events'
    ]


def test_the_series_page_and_the_occurrences_use_the_instances_index(calendar) -> None:
    conn, project = calendar
    first = {'project': project, 'after_source': None, 'after_series': '', 'limit': 50}
    after = conn.execute(_sql(repo._SERIES), first).fetchall()[-1]
    keyed = {**first, 'after_source': after[0], 'after_series': after[1]}
    page = conn.execute(_sql(repo._SERIES), keyed).fetchall()
    asked = {
        'project': project,
        'sources': [r[0] for r in page],
        'series': [r[1] for r in page],
        'skipped': sorted(SKIPPED_TYPES),
        'before_at': dt.datetime.fromisoformat('2026-11-27T00:00:00+00:00'),
        'before_date': dt.date(2026, 11, 27),
        'per_series': 60,
    }
    problems = _problems('series page', _plan(conn, _sql(repo._SERIES), first))
    problems += _problems('series page after a key', _plan(conn, _sql(repo._SERIES), keyed))
    problems += _problems('occurrences', _plan(conn, _sql(repo._OCCURRENCES), asked))
    assert not problems, '\n'.join(problems)


@pytest.mark.asyncio
async def test_the_walk_of_the_series_lists_every_series_of_enabled_calendars_of_this_library_only(
    calendar,
) -> None:
    conn, project = calendar
    wanted = conn.execute(
        'SELECT count(DISTINCT (e.source_key, e.recurring_event_id)) FROM calendar_events e '
        'JOIN calendar_sources s ON s.source_key = e.source_key '
        'WHERE e.project_id = %s AND s.enabled AND e.recurring_event_id IS NOT NULL',
        (project,),
    ).fetchone()[0]
    found: list[repo.SeriesKey] = []
    after = None
    async with async_session_factory()() as session, project_tx(session, project):
        while True:
            page = await repo.series_page(session, project, after, 500)
            found += page
            if len(page) < 500:
                break
            after = page[-1]
        newest = await repo.occurrences(
            session,
            project,
            found[:5],
            before_at=dt.datetime.fromisoformat('2026-11-27T00:00:00+00:00'),
            before_date=dt.date(2026, 11, 27),
            per_series=3,
        )
    assert len(found) == len(set(found)) == wanted
    assert found == sorted(found)  # the index's own order, so the keyset is exact
    assert all(len(v) == 3 for v in newest.values())
    assert all(
        o.start_date is not None
        and o.start_date > dt.date(2010, 8, 10) + dt.timedelta(days=365 * 6)
        for v in newest.values()
        for o in v
    )


@pytest.fixture(scope='module')
def library(pg):
    handle = seed_handle(pg, PG_SEED)
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        yield conn, uuid.UUID(handle['library'])


def test_the_count_of_the_photos_in_the_windows_walks_the_taken_index_once_per_window(
    library,
) -> None:
    conn, project = library
    first = dt.datetime.fromisoformat('2020-08-10T00:00:00')
    wheres, params = [], {'tproject': project}
    for i in range(3):
        lo = first.replace(year=first.year + i)
        params[f'tlo{i}'], params[f'thi{i}'] = lo, lo + dt.timedelta(days=3, hours=4)
        params[f'cap{i}'] = 400
        wheres.append(
            (
                's.project_id = %(tproject)s',
                f's.taken_local >= %(tlo{i})s',
                f's.taken_local < %(thi{i})s',
                's.trashed_at IS NULL',
            )
        )
    statement = re.sub(r':cap(\d)', r'%(cap\1)s', calendar_albums.counts_sql(wheres))
    nodes = _plan(conn, statement, params)
    used = {n.get('Index Name') for n in nodes}
    assert 'ix_photo_state_taken' in used, sorted(map(str, used))
    assert not [
        n for n in nodes if n['Node Type'] == 'Seq Scan' and n.get('Relation Name') == 'photo_state'
    ]
