"""Plans of the statements of the albums of calendar entries (pending the wave run: PostgreSQL 18, 100,000 photos).

Every statement is the one the code sends (``query.build`` over the album's own scope, and the statements of
``src/db/repos/calendar_albums.py`` and ``src/db/queries/library_filter/collections.py``), never a copy: each
case names the index its plan must use and no plan holds a sequential scan of ``photo_state``. The planner keeps
its defaults. The library is the 100,000 photos of ``_library_query_seed`` beside a neighbour's 200,000, with 10
albums of 10,000 overrides each, and 2,000 saved and 50 suggested albums beside a neighbour's 200,000.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import re
import uuid
from typing import TYPE_CHECKING, Any, cast

import _library_query_seed as seed
import psycopg
import pytest
from _app_plan import app_explain
from _plan_seed import analyse
from _research_seed import make_project
from fixtures.seed_cache import Seed, seed_handle
from sqlalchemy import ARRAY, Text, and_, func, literal
from sqlalchemy.dialects import postgresql

from src.db.models.library_advanced import CalendarEvent
from src.db.queries.library_filter.collections import (
    SMART_ALBUM_COUNT_SQL,
    suggested_albums_page_sql,
)
from src.db.queries.library_filter.objects import CalendarAlbumScope, LibraryScope
from src.db.repos import calendar_albums as repo
from src.domain.calendar_albums import during_rule
from src.domain.library_filter import LibraryFilterSpec
from src.services.library import query
from src.services.library.smart_albums import SMART_ALBUM_PAGE_BUDGET_MS, page_statement


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

pytestmark = pytest.mark.db

ALBUMS = 10
PER_ALBUM = 10_000
ENTRY = str(uuid.uuid4())
LO = dt.datetime(2022, 6, 14, 12, tzinfo=dt.UTC).replace(tzinfo=None)
HI = LO + dt.timedelta(days=2)
ID = 'entry-album'


def _psycopg(sql: str) -> str:
    return re.sub(r'(?<!:):(\w+)', r'%(\1)s', sql)


def explain(conn: Any, sql: str, params: dict[str, Any]) -> str:
    return '\n'.join(r[0] for r in app_explain(conn, 'EXPLAIN ' + _psycopg(sql), params).fetchall())


def _seed(conn: psycopg.Connection) -> dict[str, Any]:
    project = seed.seed_library_query(conn)
    keys = []
    for n in range(ALBUMS):
        ((key,),) = conn.execute(
            'INSERT INTO smart_albums (project_id, title, kind, rule, rule_version, pinned, revision, '
            "state) VALUES (%s, %s, 'calendar_album', %s::jsonb, 1, false, 1, %s) RETURNING smart_album_key",
            (
                project,
                f'album {n}',
                '{"match": "all", "rules": []}',
                'suggested' if n % 2 else 'saved',
            ),
        ).fetchall()
        conn.execute(
            'INSERT INTO smart_album_overrides (smart_album_key, photo_key, project_id, decision) '
            "SELECT %s, photo_key, project_id, 'added' FROM photo_state "
            'WHERE project_id = %s AND photo_key %% %s = %s ORDER BY photo_key LIMIT %s',
            (key, project, ALBUMS, n, PER_ALBUM),
        )
        keys.append(key)
    _albums(conn, project, 2_000)
    _albums(conn, make_project(conn, f'nb-{uuid.uuid4().hex[:6]}'), 200_000)
    analyse(conn, 'smart_albums', 'smart_album_overrides')
    # the visibility map of the new rows: without it the count of the saved albums is not an index-only
    # scan of ix_smart_albums_state and the planner may take the project's unique index instead
    conn.execute('VACUUM smart_albums')
    return {'project': str(project), 'album_key': keys[0]}


PG_SEED = Seed(_seed, defer_foreign_keys=('smart_albums', 'smart_album_overrides'))


@pytest.fixture(scope='module')
def planner(pg):
    """``(connection, project, the key of an album that holds overrides)``."""
    handle = seed_handle(pg, PG_SEED)
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        yield conn, uuid.UUID(handle['project']), handle['album_key']


def _albums(conn: Any, project: Any, saved: int) -> None:
    """``saved`` saved albums of a project, and 50 suggested ones."""
    conn.execute(
        'INSERT INTO smart_albums (project_id, title, kind, rule, rule_version, pinned, revision, state) '
        'SELECT %s, \'a\' || n, \'smart_album\', \'{"match": "all", "rules": []}\'::jsonb, 1, false, 1, '
        "CASE WHEN n <= 50 THEN 'suggested' ELSE 'saved' END FROM generate_series(1, %s) AS n",
        (project, saved + 50),
    )


def _album_scope(project: Any, album_key: int) -> LibraryScope:
    return LibraryScope(
        project_id=project,
        location_policy='store',
        smart_album_rules={ID: during_rule(ENTRY)},
        calendar_albums={ID: CalendarAlbumScope(album_key, {ENTRY: (LO, HI)}, meanings_on=False)},
    )


def _album_statement(project: Any, album_key: int) -> tuple[str, dict[str, Any]]:
    built = query.build(
        _album_scope(project, album_key), query.ListSpec(LibraryFilterSpec(smart_album=ID))
    )
    return built.statement('v', None, 201)


def _album_where(project: Any, album_key: int) -> tuple[list[str], dict[str, Any]]:
    built = query.build(
        _album_scope(project, album_key),
        query.ListSpec(LibraryFilterSpec(smart_album=ID)),
        prefix='pin',
    )
    return list(built.where), dict(built.params)


def test_the_albums_list_walks_the_capture_time_index_and_probes_overrides_by_key(planner) -> None:
    conn, project, album = planner
    sql, params = _album_statement(project, album)
    plan = explain(conn, sql, params)
    assert 'ix_photo_state_taken' in plan, plan
    assert 'Seq Scan on photo_state' not in plan, plan
    assert 'smart_album_overrides_pkey' in plan or 'pk_smart_album_overrides' in plan, plan


def test_the_window_count_has_no_sequential_scan_of_photo_state(planner) -> None:
    conn, project, _ = planner
    where = query.build(
        LibraryScope(
            project_id=project,
            location_policy='store',
            smart_album_rules={ID: during_rule(ENTRY)},
            calendar_albums={ID: CalendarAlbumScope(None, {ENTRY: (LO, HI)}, meanings_on=False)},
        ),
        query.ListSpec(LibraryFilterSpec(smart_album=ID)),
    )
    plan = explain(
        conn, repo.counts_sql([where.where, where.where]), {**where.params, 'cap0': 8, 'cap1': 8}
    )
    assert 'ix_photo_state_taken' in plan, plan
    assert 'Seq Scan on photo_state' not in plan, plan


def test_the_idempotent_upsert_of_an_entrys_album_uses_its_unique_index(planner) -> None:
    conn, project, _ = planner
    params = {
        'project': project, 'title': 't', 'rule': '{}', 'rule_version': 1, 'mode': 'sync', 'key': 1,
    }  # fmt: skip
    plan = explain(conn, repo.MAKE_SAVED.text, params)
    assert 'uq_smart_albums_calendar_event' in plan, plan
    many = {
        'project': project, 'rule_version': 1, 'keys': [1, 2], 'titles': ['a', 'b'], 'rules': ['{}', '{}'],
        'states': ['suggested', 'suggested'],
    }  # fmt: skip
    plan = explain(conn, repo.INSERT_MANY.text, many)
    assert 'uq_smart_albums_calendar_event' in plan, plan


def test_the_suggestions_and_their_cap_read_the_state_index(planner) -> None:
    conn, project, _ = planner
    for sql, params in (
        (suggested_albums_page_sql(after=False), {'project': project, 'lim': 51}),
        (suggested_albums_page_sql(after=True), {'project': project, 'lim': 51, 'after': 10**12}),
        (repo.SUGGESTED_COUNT_SQL, {'project': project}),
        (SMART_ALBUM_COUNT_SQL, {'project': project}),
    ):
        plan = explain(conn, sql, params)
        assert 'ix_smart_albums_state' in plan, plan
        assert 'Seq Scan on smart_albums' not in plan, plan


# --- the statements of the albums of entries that read or write by key (pending the wave run) -------------------
# Each is the statement the function of ``src/db/repos/calendar_albums.py`` (or ``library_calendar.py``) sends,
# taken from the function itself with a session that records it, never a copy. The calendar is 30,000 entries of
# 200 calendars, 10,000 of them with an album, beside a neighbour of the same size and 500 albums of 200 overrides.

ENTRIES = 30_000
LINKED = 10_000
OVERRIDDEN_ALBUMS = 500
OVERRIDES_EACH = 200


class _Empty:
    def __iter__(self):
        return iter(())

    def all(self) -> list[Any]:
        return []

    def first(self) -> None:
        return None

    def scalars(self):
        return iter(())


class _Recorder:
    """A session that keeps the statement it was asked to run and answers nothing."""

    def __init__(self) -> None:
        self.statement: Any = None
        self.params: dict[str, Any] = {}

    @property
    def session(self) -> AsyncSession:
        return cast('AsyncSession', self)

    async def execute(self, statement: Any, params: dict[str, Any] | None = None) -> _Empty:
        self.statement, self.params = statement, params or {}
        return _Empty()


def _seed_calendar(conn: Any, project: uuid.UUID) -> None:
    p = {'p': project, 'n': ENTRIES, 'linked': LINKED}
    for sql in (
        (
            'INSERT INTO calendar_accounts (project_id, provider, display_name, status) '
            "SELECT %(p)s, 'ics_file', 'a' || g, 'active' FROM generate_series(1, 20) g"
        ),
        (
            'INSERT INTO calendar_sources (project_id, account_key, external_id, title, time_zone, enabled) '
            'SELECT %(p)s, (SELECT min(account_key) FROM calendar_accounts WHERE project_id = %(p)s) '
            "+ mod(g, 20), 'c-' || g, 't', 'UTC', true FROM generate_series(1, 200) g"
        ),
        (
            'INSERT INTO calendar_events (project_id, source_key, external_id, summary, start_at, time_zone, '
            'event_type, status, visibility, updated_at) SELECT %(p)s, '
            '(SELECT min(source_key) FROM calendar_sources WHERE project_id = %(p)s) + mod(g, 200), '
            "'e-' || g, 's', TIMESTAMPTZ '2019-01-01' + g * interval '1 hour', 'UTC', 'default', "
            "'confirmed', 'default', now() FROM generate_series(1, %(n)s) g"
        ),
        (
            'INSERT INTO smart_albums (project_id, title, kind, rule, rule_version, pinned, revision, state, '
            "mode, calendar_event_key) SELECT %(p)s, 'c' || k, 'calendar_album', "
            '\'{"match": "all", "rules": []}\'::jsonb, 1, false, 1, '
            "CASE mod(k, 3) WHEN 0 THEN 'suggested' WHEN 1 THEN 'saved' ELSE 'dismissed' END, "
            "CASE WHEN mod(k, 2) = 0 THEN 'add_only' ELSE 'sync' END, k FROM "
            '(SELECT calendar_event_key AS k FROM calendar_events WHERE project_id = %(p)s '
            'ORDER BY 1 LIMIT %(linked)s) e'
        ),
    ):
        conn.execute(sql, p)


@pytest.fixture(scope='module')
def calendars(planner):
    """``(connection, project, the entry keys asked for, the calendar they belong to)``."""
    conn, project, _ = planner
    neighbour = make_project(conn, f'nbc-{uuid.uuid4().hex[:6]}')
    _seed_calendar(conn, project)
    _seed_calendar(conn, neighbour)
    conn.execute('SET session_replication_role = replica')
    conn.execute(
        'INSERT INTO smart_album_overrides (smart_album_key, photo_key, project_id, decision) '
        "SELECT a.smart_album_key, g, a.project_id, CASE WHEN g %% 5 = 0 THEN 'removed' ELSE 'pinned' END "
        'FROM (SELECT smart_album_key, project_id FROM smart_albums WHERE project_id = %s '
        'AND kind = %s ORDER BY smart_album_key LIMIT %s) a CROSS JOIN generate_series(1, %s) g',
        (neighbour, 'calendar_album', OVERRIDDEN_ALBUMS, OVERRIDES_EACH),
    )
    conn.execute('RESET session_replication_role')
    analyse(conn, 'calendar_events', 'calendar_sources', 'smart_albums', 'smart_album_overrides')
    ((low,),) = conn.execute(
        'SELECT min(calendar_event_key) FROM calendar_events WHERE project_id = %s', (project,)
    ).fetchall()
    ((source,),) = conn.execute(
        'SELECT source_key FROM calendar_events WHERE calendar_event_key = %s', (low + 40,)
    ).fetchall()
    albums = [
        r[0]
        for r in conn.execute(
            'SELECT smart_album_key FROM smart_albums WHERE project_id = %s AND kind = %s '
            'ORDER BY smart_album_key LIMIT 3',
            (neighbour, 'calendar_album'),
        )
    ]
    return conn, project, [low + 40, low + 41, low + 42], source, albums


def _plan_of(conn: Any, recorded: _Recorder) -> str:
    statement = recorded.statement
    if hasattr(statement, 'compile') and not hasattr(statement, 'text'):
        sql = str(
            statement.compile(dialect=postgresql.dialect(), compile_kwargs={'literal_binds': True})
        )
        return explain(conn, sql.replace('%', '%%'), {})
    return explain(conn, str(statement), recorded.params)


def _by_entry_key(plan: str) -> bool:
    """An album is probed by its entry's key: the unique index (project, entry) or the foreign-key index (entry)."""
    return 'uq_smart_albums_calendar_event' in plan or 'ix_smart_albums_calendar_event_key' in plan


def _no_scan(plan: str, *tables: str) -> None:
    for table in tables:
        assert f'Seq Scan on {table}' not in plan, plan


def test_the_suggestion_candidates_are_read_by_key_and_probe_the_album_by_its_unique_index(
    calendars,
) -> None:
    conn, project, keys, *_ = calendars
    recorded = _Recorder()
    asyncio.run(repo.candidates(recorded.session, project, keys))
    plan = _plan_of(conn, recorded)
    assert 'calendar_events_pkey' in plan or 'pk_calendar_events' in plan, plan
    assert _by_entry_key(plan), plan
    _no_scan(plan, 'calendar_events', 'smart_albums')


def test_the_freeze_read_walks_the_entries_of_a_calendar_and_their_albums_by_the_unique_index(
    calendars,
) -> None:
    conn, project, _, source, _ = calendars
    recorded = _Recorder()
    where = and_(
        CalendarEvent.source_key == source,
        CalendarEvent.external_id == func.any(literal(['e-40', 'e-41'], type_=ARRAY(Text()))),
    )
    asyncio.run(repo.albums_of_entries(recorded.session, project, where))
    plan = _plan_of(conn, recorded)
    assert 'uq_calendar_events_source_external' in plan, plan
    assert _by_entry_key(plan), plan
    _no_scan(plan, 'calendar_events', 'smart_albums')


def test_the_add_only_albums_of_entries_use_the_albums_unique_index(calendars) -> None:
    conn, project, keys, *_ = calendars
    recorded = _Recorder()
    asyncio.run(repo.add_only_albums(recorded.session, project, keys))
    plan = _plan_of(conn, recorded)
    assert _by_entry_key(plan), plan
    _no_scan(plan, 'smart_albums')


def test_the_override_counts_of_a_page_of_albums_read_the_primary_key(calendars) -> None:
    conn, _, _, _, albums = calendars
    recorded = _Recorder()
    asyncio.run(repo.override_counts(recorded.session, albums))
    plan = _plan_of(conn, recorded)
    assert 'smart_album_overrides_pkey' in plan or 'pk_smart_album_overrides' in plan, plan
    _no_scan(plan, 'smart_album_overrides')


def test_the_override_upsert_arbitrates_on_the_primary_key(calendars) -> None:
    conn, project, _, _, albums = calendars
    recorded = _Recorder()
    asyncio.run(repo.set_overrides(recorded.session, project, albums[0], [1, 2, 3], 'added'))
    plan = _plan_of(conn, recorded)
    assert 'smart_album_overrides_pkey' in plan or 'pk_smart_album_overrides' in plan, plan


def test_the_pin_statement_never_scans_photo_state_and_arbitrates_on_the_primary_key(
    planner,
) -> None:
    conn, project, album = planner
    where, params = _album_where(project, album)
    recorded = _Recorder()
    asyncio.run(repo.pin_photos(recorded.session, project, album, where, params))
    plan = _plan_of(conn, recorded)
    assert 'smart_album_overrides_pkey' in plan or 'pk_smart_album_overrides' in plan, plan
    _no_scan(plan, 'photo_state')


def test_dropping_the_albums_of_hidden_entries_walks_the_entries_of_a_calendar_by_key(
    calendars,
) -> None:
    conn, project, _, source, _ = calendars
    recorded = _Recorder()
    asyncio.run(repo.drop_hidden_albums(recorded.session, project, source, ['e-40', 'e-41']))
    plan = _plan_of(conn, recorded)
    assert 'uq_calendar_events_source_external' in plan, plan
    assert _by_entry_key(plan), plan
    _no_scan(plan, 'calendar_events', 'smart_albums')


def test_the_candidates_list_walks_the_capture_time_index_and_probes_overrides_by_key(
    planner,
) -> None:
    conn, project, album = planner
    window = {ENTRY: (LO, HI)}
    scope = LibraryScope(
        project_id=project,
        location_policy='store',
        smart_album_rules={ID: during_rule(ENTRY), 'candidates:' + ID: during_rule(ENTRY)},
        calendar_albums={
            ID: CalendarAlbumScope(album, window, meanings_on=False),
            'candidates:' + ID: CalendarAlbumScope(
                album, window, meanings_on=False, candidates=True
            ),
        },
    )
    built = query.build(scope, query.ListSpec(LibraryFilterSpec(smart_album='candidates:' + ID)))
    sql, params = built.statement('v', None, 201)
    plan = explain(conn, sql, params)
    assert 'ix_photo_state_taken' in plan, plan
    assert 'Seq Scan on photo_state' not in plan, plan
    assert 'smart_album_overrides_pkey' in plan or 'pk_smart_album_overrides' in plan, plan


def test_the_marks_of_a_page_and_the_take_out_statements_use_the_primary_keys(planner) -> None:
    conn, project, album = planner
    keys = {'album': album, 'keys': [1, 2, 3]}
    plan = explain(conn, repo.candidate_marks_sql(meanings_on=True), {**keys, 'project': project})
    assert 'Seq Scan on photo_state' not in plan, plan
    assert 'smart_album_overrides_pkey' in plan or 'pk_smart_album_overrides' in plan, plan
    for statement in (repo._OVERRIDES_OF, repo._RESTORE_ADDED, repo._CLEAR_REMOVED):
        plan = explain(conn, statement.text, keys)
        assert 'Seq Scan on smart_album_overrides' not in plan, plan
        assert 'smart_album_overrides_pkey' in plan or 'pk_smart_album_overrides' in plan, plan


# --- the counts and covers of a page of albums (pending the wave run) ----------------------------------------------
# One statement counts and covers every album of a page (``smart_albums.counted``). The albums of entries held
# an OR with a probe of their overrides, so a count read every photo of the library through the created-output
# tests and a page of more than a few albums ran over its budget (a 4,877-photo library: about 60 ms an album).
# The test of an album now leads with its reach (the window, or the photos the album holds as added or pinned).

PAGE_ALBUMS = 25
HELD = 200
WINDOW_DAYS = 2


@pytest.fixture(scope='module')
def page(planner):
    """``(connection, project, the statement of a page of PAGE_ALBUMS albums and its values)``: calendar albums
    of 2-day windows of the library, two in five holding :data:`HELD` photos the person added (an album that
    holds thousands is counted to its cap, which no page of a hundred albums does inside a budget)."""
    conn, project, _ = planner
    ((first, last),) = conn.execute(
        'SELECT min(taken_local), max(taken_local) FROM photo_state WHERE project_id = %s',
        (project,),
    ).fetchall()
    keys = []
    for n in range(PAGE_ALBUMS):
        ((key,),) = conn.execute(
            'INSERT INTO smart_albums (project_id, title, kind, rule, rule_version, pinned, revision, state) '
            "VALUES (%s, %s, 'calendar_album', %s::jsonb, 1, false, 1, 'suggested') RETURNING smart_album_key",
            (project, f'page {n}', '{"match": "all", "rules": []}'),
        ).fetchall()
        keys.append(key)
        if n % 5 < 2:
            conn.execute(
                'INSERT INTO smart_album_overrides (smart_album_key, photo_key, project_id, decision) '
                "SELECT %s, photo_key, project_id, 'added' FROM photo_state WHERE project_id = %s "
                'AND photo_key %% %s = %s ORDER BY photo_key LIMIT %s',
                (key, project, PAGE_ALBUMS, n, HELD),
            )
    conn.execute('ANALYZE smart_album_overrides')
    step = (last - first) / PAGE_ALBUMS
    entries = [str(uuid.uuid4()) for _ in keys]
    scope = LibraryScope(
        project_id=project,
        location_policy='store',
        smart_album_rules={f'a{i}': during_rule(e) for i, e in enumerate(entries)},
        calendar_albums={
            f'a{i}': CalendarAlbumScope(
                key,
                {entries[i]: (first + step * i, first + step * i + dt.timedelta(days=WINDOW_DAYS))},
                meanings_on=True,
            )
            for i, key in enumerate(keys)
        },
    )
    rows = [
        {
            'smart_album_id': f'a{i}',
            'kind': 'calendar_album',
            'rule': during_rule(entries[i]),
            'smart_album_key': key,
        }
        for i, key in enumerate(keys)
    ]
    sql, params = page_statement(scope, rows)
    return conn, project, sql, params


def _page_plan(page_, options: str = '') -> str:
    conn, project, sql, params = page_
    statement = f'EXPLAIN {options} {_psycopg(sql)}'
    return '\n'.join(r[0] for r in app_explain(conn, statement, params, project=project).fetchall())


def test_the_counts_and_covers_of_a_page_of_albums_read_no_photo_outside_the_albums(page) -> None:
    plan = _page_plan(page)
    assert 'Seq Scan on photo_state' not in plan, plan
    assert 'ix_photo_state_taken' in plan, plan
    assert 'smart_album_overrides_pkey' in plan or 'pk_smart_album_overrides' in plan, plan


def test_a_page_of_albums_is_counted_and_covered_inside_the_budget_as_the_application_role(
    page,
) -> None:
    plan = _page_plan(page, '(ANALYZE, TIMING OFF)')
    took = sum(float(m) for m in re.findall(r'(?:Planning|Execution) Time: ([0-9.]+) ms', plan))
    assert took < SMART_ALBUM_PAGE_BUDGET_MS / 2, f'{took} ms\n{plan}'
