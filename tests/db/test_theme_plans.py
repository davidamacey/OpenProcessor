"""Plans of the theme and occasion memories' statements (pending the wave run: needs PostgreSQL 18 and a
library of 100,000 photos with three theme meanings of 3,000 matches each, 30 people, a place for every
photo, 300 events, 3,000 calendar entries and 2,000 accepted matches beside a neighbour's rows).

Every statement of ``theme_reads`` (T1 person groups, T2 place groups, T3 generic groups, T4 the photos of one
scope) and ``library_occasion_reads`` (the window counts, the linked birthdays, the accepted matches) is
captured from the code that runs it, then explained as the owner role with the planner at its defaults: the
plan must name the index of the statement and hold no sequential scan of a large table.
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
from _storage_seed import analyser
from sqlalchemy import event
from sqlalchemy.engine import Engine
from test_memory_plans import LARGE, MEMBERS_OF_ENTITY, _check

from src.config.project_context import bind_project
from src.db.repos import library_occasion_reads as occasions, theme_reads as themes
from src.db.session import async_session_factory, project_tx
from src.services.library.calendar.birthdays import BIRTHDAY
from src.services.library.memories.eligibility import eligibility
from src.services.projects.records import record_from_row
from src.services.projects.store import get_row


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

MEANINGS = 3
MATCH_EVERY = 33
"""One photo in 33 matches each meaning: 3,000 matches of 100,000."""
PEOPLE = 30
EVENTS = 300
ENTRIES = 3_000
ACCEPTED = 2_000
THE_LARGE = LARGE | {'photo_places', 'calendar_events', 'calendar_matches'}


@pytest.fixture(scope='module')
def library(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = seed.seed_library_query(conn)
        gen = analyser(conn, 'memories', 'plan', '1')
        with seed.seed.unchecked_loading(conn):
            for kind, count in (('meaning', MEANINGS), ('person', PEOPLE), ('event', EVENTS)):
                conn.execute(
                    'INSERT INTO entities (project_id, kind, analyser_id) '
                    'SELECT %s, %s, %s FROM generate_series(1, %s)',
                    (project, kind, gen, count),
                )
            conn.execute(
                'INSERT INTO entity_state (entity_key, project_id, kind, name, name_key, state, '
                'member_count, revision, updated_at) SELECT e.entity_key, e.project_id, e.kind, '
                "'n' || e.entity_key, 'n' || e.entity_key, 'active', 300, 1, now() FROM entities e "
                "WHERE e.project_id = %s AND e.kind IN ('meaning', 'person', 'event')",
                (project,),
            )
            conn.execute(
                'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, '
                "source, weight) SELECT m.entity_key, p.project_id, 'photo', p.photo_key, 'machine', 0.5 "
                'FROM photos p JOIN (SELECT e.entity_key, row_number() OVER (ORDER BY e.entity_key) - 1 '
                "AS n FROM entities e WHERE e.project_id = %s AND e.kind = 'meaning') m "
                'ON p.photo_key %% %s = m.n WHERE p.project_id = %s',
                (project, MATCH_EVERY, project),
            )
            conn.execute(
                'INSERT INTO faces (project_id, photo_key, face_id, analyser_id, bbox, landmarks, '
                'det_score, side_px) SELECT project_id, photo_key, gen_random_uuid(), %s, '
                "'{0.1,0.1,0.3,0.3}', array_fill(0.5::real, ARRAY[10]), 0.9, 80 FROM photos "
                'WHERE project_id = %s AND photo_key %% 5 = 0',
                (gen, project),
            )
            conn.execute(
                'INSERT INTO face_state (face_key, project_id, person_entity_key, person_state) '
                "SELECT f.face_key, f.project_id, p.entity_key, 'assigned' FROM faces f JOIN "
                '(SELECT entity_key, row_number() OVER (ORDER BY entity_key) - 1 AS n FROM entities '
                "WHERE project_id = %s AND kind = 'person') p ON f.face_key %% %s = p.n "
                'WHERE f.project_id = %s',
                (project, PEOPLE, project),
            )
            # The shared library seed already places its located photos; this plan wants a town on
            # three photos in four, so it replaces those rows.
            conn.execute('DELETE FROM photo_places WHERE project_id = %s', (project,))
            conn.execute(
                'INSERT INTO photo_places (photo_key, project_id, analyser_id, geonames_id, '
                'country_code, admin1, locality) SELECT photo_key, project_id, %s, '
                'CASE WHEN photo_key %% 4 <> 0 THEN 1000 + photo_key %% 50 END, '
                "(ARRAY['PT','ES','FR','DE','CH','IT','GB'])[1 + photo_key %% 7], "
                "(ARRAY['11','12','13'])[1 + photo_key %% 3], 'town' FROM photos WHERE project_id = %s",
                (gen, project),
            )
            conn.execute(
                'INSERT INTO event_details (entity_key, project_id, start_local, end_local, '
                'photo_count, away_from_home, segmenter_version, analyser_id, place_label) '
                "SELECT e.entity_key, e.project_id, TIMESTAMP '2020-01-01' + (e.entity_key %% 900) * "
                "INTERVAL '1 day', TIMESTAMP '2020-01-01' + (e.entity_key %% 900) * INTERVAL '1 day' "
                "+ INTERVAL '2 hours', 30, false, 'plan', %s, 'Sintra' FROM entities e "
                "WHERE e.project_id = %s AND e.kind = 'event'",
                (gen, project),
            )
            conn.execute(
                'INSERT INTO calendar_accounts (project_id, provider, display_name, status) '
                "VALUES (%s, 'ics_file', 'plan', 'active')",
                (project,),
            )
            conn.execute(
                'INSERT INTO calendar_sources (project_id, account_key, external_id, title, '
                'time_zone, enabled) SELECT %s, (SELECT min(account_key) FROM calendar_accounts '
                "WHERE project_id = %s), 'c-' || g, 't', 'UTC', true FROM generate_series(1, 5) g",
                (project, project),
            )
            conn.execute(
                'INSERT INTO calendar_events (project_id, source_key, external_id, summary, '
                'start_date, time_zone, event_type, status, visibility, updated_at, '
                'person_entity_key) SELECT %s, (SELECT min(source_key) FROM calendar_sources '
                "WHERE project_id = %s) + mod(g, 5), 'e-' || g, 's', DATE '2019-01-01' + g, 'UTC', "
                "CASE WHEN mod(g, 30) = 0 THEN %s ELSE 'default' END, 'confirmed', 'default', now(), "
                'CASE WHEN mod(g, 30) = 0 THEN (SELECT min(entity_key) FROM entities WHERE '
                "project_id = %s AND kind = 'person') + mod(g, %s) END FROM generate_series(1, %s) g",
                (project, project, BIRTHDAY, project, PEOPLE, ENTRIES),
            )
            conn.execute(
                'INSERT INTO calendar_matches (project_id, calendar_event_key, event_entity_key, '
                'score, reasons, state) SELECT %s, c.calendar_event_key, (SELECT min(entity_key) '
                "FROM entities WHERE project_id = %s AND kind = 'event') + mod(c.calendar_event_key, "
                "%s), 0.8, '[]', 'accepted' FROM (SELECT calendar_event_key FROM calendar_events "
                'WHERE project_id = %s ORDER BY calendar_event_key LIMIT %s) c',
                (project, project, EVENTS, project, ACCEPTED),
            )
        seed.seed.vacuum(
            conn,
            'entities',
            'entity_state',
            'membership_state',
            'faces',
            'face_state',
            'photo_places',
            'event_details',
            'calendar_events',
            'calendar_matches',
            'calendar_sources',
        )
        yield conn, project


def _insert_free(statement: str) -> bool:
    return statement.lstrip().upper().startswith(('SELECT', 'WITH'))


async def test_every_theme_and_occasion_statement_names_its_index_and_scans_no_large_table(
    library,
) -> None:
    conn, project = library
    captured: list[tuple[str, str, Any]] = []
    label = {'name': ''}

    def capture(
        _conn: Any, _cursor: Any, statement: str, parameters: Any, _context: Any, _many: Any
    ) -> None:
        if label['name'] and _insert_free(statement) and not binds_settings(statement):
            captured.append((label['name'], statement, parameters))

    expected: dict[str, str | None] = {}

    async def step(name: str, index: str | None, call: Any) -> Any:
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
        meanings = [
            r[0]
            for r in conn.execute(
                "SELECT entity_key FROM entities WHERE project_id = %s AND kind = 'meaning' "
                'ORDER BY entity_key',
                (project,),
            ).fetchall()
        ]
        person = conn.execute(
            "SELECT min(entity_key) FROM entities WHERE project_id = %s AND kind = 'person'",
            (project,),
        ).fetchone()[0]
        first = dt.datetime.combine(dt.date(2020, 3, 1), dt.time.min)
        windows = [
            (first + dt.timedelta(days=30 * i), first + dt.timedelta(days=30 * i + 3))
            for i in range(40)
        ]
        where, params = e.where, e.params
        async with async_session_factory()() as session, project_tx(session, project):
            await step(
                'person groups',
                MEMBERS_OF_ENTITY,
                themes.person_groups(
                    session, project, meanings, where, params, min_photos=20, top=20
                ),
            )
            await step(
                'place groups',
                MEMBERS_OF_ENTITY,
                themes.place_groups(
                    session, project, meanings, where, params, min_photos=20, top=20
                ),
            )
            await step(
                'generic groups',
                MEMBERS_OF_ENTITY,
                themes.generic_groups(session, project, meanings, where, params),
            )
            await step(
                'scoped photos of a person',
                # a person scope starts from that person's faces, which is the bound that matters
                f'{MEMBERS_OF_ENTITY}|ix_face_state_person_entity_key',
                themes.scoped_photos(
                    session,
                    project,
                    meanings[0],
                    person_key=person,
                    place=None,
                    where=where,
                    params=params,
                    limit=5_000,
                ),
            )
            await step(
                'scoped photos of a place',
                MEMBERS_OF_ENTITY,
                themes.scoped_photos(
                    session,
                    project,
                    meanings[0],
                    person_key=None,
                    place='locality:1001',
                    where=where,
                    params=params,
                    limit=5_000,
                ),
            )
            await step(
                'window counts',
                'ix_photo_state_taken',
                occasions.range_counts(session, project, windows, where, params, 5_000),
            )
            # birthday_days runs two statements since 9685fedff (L-P): the birth dates (ix_person_details_birthday;
            # its plan is proven in test_memories8_plans) and the linked entries
            await step(
                'linked birthdays',
                'ix_calendar_events_person_entity_key|ix_calendar_events_date'
                '|ix_person_details_birthday',
                occasions.birthday_days(session, project, BIRTHDAY),
            )
            await step(
                'accepted matches',
                'uq_calendar_matches_match_id',
                occasions.accepted_matches(session, project, occasions.NO_MATCH, 500),
            )
            await step(
                'accepted matches after a key',
                'uq_calendar_matches_match_id',
                occasions.accepted_matches(session, project, uuid.UUID(int=1 << 126), 500),
            )
    finally:
        event.remove(Engine, 'before_cursor_execute', capture)

    problems = [
        f'{name}: no statement was captured'
        for name in expected
        if name not in {c[0] for c in captured}
    ]
    for name, statement, parameters in captured:
        if name in expected:
            problems += _check_in(conn, name, expected[name], statement, parameters)
    assert not problems, '\n'.join(problems)


def _check_in(conn: Any, name: str, index: str | None, statement: str, params: Any) -> list[str]:
    """:func:`test_memory_plans._check` with the larger tables of this fixture counted as large."""
    plan = app_explain(conn, 'EXPLAIN (FORMAT JSON) ' + statement, params).fetchone()[0]
    plan = plan if isinstance(plan, list) else json.loads(plan)
    nodes = list(_walk(plan[0]['Plan']))
    problems = _check(conn, name, index, statement, params)
    problems += [
        f'{name}: sequential scan of {n["Relation Name"]} (plan rows {n.get("Plan Rows")})'
        for n in nodes
        if n['Node Type'] == 'Seq Scan' and n.get('Relation Name') in THE_LARGE - LARGE
    ]
    return problems


def _walk(plan: dict[str, Any]):
    yield plan
    for child in plan.get('Plans', []):
        yield from _walk(child)
