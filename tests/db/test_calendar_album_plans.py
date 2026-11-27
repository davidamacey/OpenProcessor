"""Plans of the statements of the albums of calendar entries (pending the wave run: PostgreSQL 18, 100,000 photos).

Every statement is the one the code sends (``query.build`` over the album's own scope, and the statements of
``src/db/repos/calendar_albums.py`` and ``src/db/queries/library_filter/collections.py``), never a copy: each
case names the index its plan must use and no plan holds a sequential scan of ``photo_state``. The planner keeps
its defaults. The library is the 100,000 photos of ``_library_query_seed`` beside a neighbour's 200,000, with 10
albums of 10,000 overrides each, and 2,000 saved and 50 suggested albums beside a neighbour's 200,000.
"""

from __future__ import annotations

import datetime as dt
import re
import uuid
from typing import Any

import _library_query_seed as seed
import psycopg
import pytest
from _plan_seed import analyse
from _research_seed import make_project

from src.db.queries.library_filter.collections import (
    SMART_ALBUM_COUNT_SQL,
    suggested_albums_page_sql,
)
from src.db.queries.library_filter.objects import CalendarAlbumScope, LibraryScope
from src.db.repos import calendar_albums as repo
from src.domain.calendar_albums import during_rule
from src.domain.library_filter import LibraryFilterSpec
from src.services.library import query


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
    return '\n'.join(r[0] for r in conn.execute('EXPLAIN ' + _psycopg(sql), params).fetchall())


@pytest.fixture(scope='module')
def planner(pg):
    """``(connection, project, the key of an album that holds overrides)``."""
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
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
        yield conn, project, keys[0]


def _albums(conn: Any, project: Any, saved: int) -> None:
    """``saved`` saved albums of a project, and 50 suggested ones."""
    conn.execute(
        'INSERT INTO smart_albums (project_id, title, kind, rule, rule_version, pinned, revision, state) '
        'SELECT %s, \'a\' || n, \'smart_album\', \'{"match": "all", "rules": []}\'::jsonb, 1, false, 1, '
        "CASE WHEN n <= 50 THEN 'suggested' ELSE 'saved' END FROM generate_series(1, %s) AS n",
        (project, saved + 50),
    )


def _album_statement(project: Any, album_key: int) -> tuple[str, dict[str, Any]]:
    scope = LibraryScope(
        project_id=project,
        location_policy='store',
        smart_album_rules={ID: during_rule(ENTRY)},
        calendar_albums={ID: CalendarAlbumScope(album_key, {ENTRY: (LO, HI)}, meanings_on=False)},
    )
    built = query.build(scope, query.ListSpec(LibraryFilterSpec(smart_album=ID)))
    return built.statement('v', None, 201)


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
