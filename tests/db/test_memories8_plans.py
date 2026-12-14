"""Plans of the chapter 8 statements that read an index of revision 0026 (pending the wave run: PostgreSQL 18).

The frame: a project beside a neighbour that holds as many rows, each table loaded by a function registered
with ``@seeded`` (one ``generate_series`` statement per table, with the foreign-key triggers off, the rows
consistent), every table analysed, the planner on its defaults. A lane that adds a statement appends a loader
for the rows it needs and one test function that explains the statement and asserts the index it names and no
sequential scan of its table; it edits nothing above its own lines.

Statement P1 (lanes L-P, L-M2), the birthdays of a day, is B8's.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Callable
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _plan_seed import analyse
from _research_seed import make_project
from _site_plan import plan_of, plan_of_call
from fixtures.seed_cache import Seed, seed_handle

from src.db.repos.library_events import PINNED_SQL
from src.db.repos.library_memory_views import CARDS_BY_KEYS_SQL
from src.db.repos.library_memory_writes import (
    DELETE_CLEANABLE_SQL,
    EARLIER_SETS_SQL,
    HELD_BY_PHOTOS_SQL,
    LOCK_CLEANABLE_SQL,
    ORPHANS_SQL,
    TWIN_MARKS_SQL,
)
from src.db.repos.library_occasion_reads import BIRTH_DATES_SQL
from src.db.repos.library_ranking_reads import COUNT_SQL, DECISIONS_SQL, FIRST_COUNT, PAGE
from src.db.repos.memory_surfaced import (
    INSERT_SQL,
    LAST_SURFACED_SQL,
    OPENED_SQL,
    PHOTO_SETS_SQL,
    PICKS_OF_DAYS_SQL,
    RECENT_SQL,
    candidate_page,
    candidate_sql,
)
from src.db.repos.person_details import BIRTHDAYS_ON_SQL, BY_PERSON_ID_SQL


pytestmark = pytest.mark.db

PERSONS = 30_000
SEEDED: list[tuple[str, Callable[[Any, uuid.UUID, int], None]]] = []
"""``(table, loader)``: ``loader(conn, project, base)`` writes the project's rows, entity keys above ``base``."""


def seeded(table: str) -> Callable[[Callable[[Any, uuid.UUID, int], None]], Callable[..., None]]:
    def register(loader: Callable[[Any, uuid.UUID, int], None]) -> Callable[..., None]:
        SEEDED.append((table, loader))
        return loader

    return register


def explain(conn: Any, statement: str, params: dict[str, Any]) -> str:
    rows = app_explain(conn, 'EXPLAIN ' + statement, params)
    return '\n'.join(r[0] for r in rows.fetchall())


def assert_plan(conn: Any, params: dict[str, Any], statement: str, table: str, index: str) -> None:
    found = explain(conn, statement, params)
    assert index in found, f'{index} is not used:\n{found}'
    assert f'Seq Scan on {table}' not in found, found
    assert f'Parallel Seq Scan on {table}' not in found, found


@seeded('person_details')
def _persons(conn: Any, project: uuid.UUID, base: int) -> None:
    """A person in 30,000 has a birth date, spread over the 366 days of a year (29 February included)."""
    conn.execute(
        'INSERT INTO person_details (entity_key, project_id, birth_month, birth_day, birth_year) '
        'SELECT %(base)s + g, %(p)s, m, d, 1950 + mod(g, 70) FROM generate_series(1, %(n)s) g '
        "CROSS JOIN LATERAL (SELECT EXTRACT(month FROM DATE '2024-01-01' + mod(g, 366))::int AS m, "
        "EXTRACT(day FROM DATE '2024-01-01' + mod(g, 366))::int AS d) AS day",
        {'p': project, 'base': base, 'n': PERSONS},
    )


EVENTS = 60_000
EVENT_KEYS = 100_000
"""The events' entity keys start above the persons' (PERSONS), so both loaders of entity_state fit one table."""


@seeded('entity_state')
def _events(conn: Any, project: uuid.UUID, base: int) -> None:
    """An event in 60,000; one in ten carries a note."""
    conn.execute(
        'INSERT INTO entity_state (entity_key, project_id, kind, state, revision, updated_at, note) '
        "SELECT %(base)s + g, %(p)s, 'event', 'active', 1, now(), CASE WHEN mod(g, 10) = 0 THEN 'n' END "
        'FROM generate_series(1, %(n)s) g',
        {'p': project, 'base': base + EVENT_KEYS, 'n': EVENTS},
    )


@seeded('calendar_matches')
def _matches(conn: Any, project: uuid.UUID, base: int) -> None:
    """A match on one event in five, one in four of them accepted."""
    conn.execute(
        'INSERT INTO calendar_matches (project_id, calendar_event_key, event_entity_key, score, reasons, state) '
        "SELECT %(p)s, %(base)s + g, %(base)s + g, 0.9, '{}'::jsonb, "
        "CASE WHEN mod(g, 20) = 0 THEN 'accepted' ELSE 'suggested' END "
        'FROM generate_series(1, %(n)s, 5) g',
        {'p': project, 'base': base + EVENT_KEYS, 'n': EVENTS},
    )


def _seed(conn: psycopg.Connection) -> dict[str, str]:
    project = make_project(conn, f'm8-{uuid.uuid4().hex[:8]}')
    other = make_project(conn, f'm8-{uuid.uuid4().hex[:8]}')
    conn.execute('SET session_replication_role = replica')
    for _table, loader in SEEDED:
        loader(conn, project, 0)
        loader(conn, other, 1_000_000)
    conn.execute('RESET session_replication_role')
    analyse(conn, *sorted({table for table, _ in SEEDED}))
    return {'project': str(project)}


PG_SEED = Seed(_seed)


@pytest.fixture(scope='module')
def planner(pg):
    """``(connection, params)``: a project beside a neighbour that holds as many rows."""
    handle = seed_handle(pg, PG_SEED)
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        yield conn, {'p': uuid.UUID(handle['project']), 'month': 3, 'day': 14}


def test_p1_the_birthdays_of_a_day_use_the_birthday_index(planner) -> None:
    conn, params = planner
    statement = (
        BIRTHDAYS_ON_SQL.text.replace(':project', '%(p)s')
        .replace(':month', '%(month)s')
        .replace(':days', '%(days)s')
        .replace(':excluded', '%(excluded)s')
    )
    found = explain(
        conn,
        statement,
        {'p': params['p'], 'month': 2, 'days': [28, 29], 'excluded': [3, 4, 5]},
    )
    assert 'ix_person_details_birthday' in found, found
    assert 'Seq Scan on person_details' not in found, found


@seeded('entities')
def _entities(conn: Any, project: uuid.UUID, base: int) -> None:
    """The persons of ``person_details`` as entities (the viewer reads a birth date by the person's wire id)."""
    conn.execute(
        'INSERT INTO entities (entity_key, project_id, kind) '
        "OVERRIDING SYSTEM VALUE SELECT %(base)s + g, %(p)s, 'person' FROM generate_series(1, %(n)s) g",
        {'p': project, 'base': base, 'n': PERSONS},
    )


@seeded('entity_state')
def _entity_states(conn: Any, project: uuid.UUID, base: int) -> None:
    """The persons of ``person_details`` as named, shown people."""
    conn.execute(
        'INSERT INTO entity_state (entity_key, project_id, kind, name, state, revision, updated_at) '
        "SELECT %(base)s + g, %(p)s, 'person', 'n' || g, 'active', 0, now() FROM generate_series(1, %(n)s) g",
        {'p': project, 'base': base, 'n': PERSONS},
    )


def test_the_birth_dates_of_the_people_of_a_photo_use_the_entity_id_and_the_primary_key(
    planner,
) -> None:
    conn, params = planner
    ids = [
        r[0]
        for r in conn.execute(
            'SELECT entity_id FROM entities WHERE project_id = %(p)s ORDER BY entity_key LIMIT 12',
            params,
        ).fetchall()
    ]
    statement = BY_PERSON_ID_SQL.text.replace(':p', '%(p)s').replace(':ids', '%(ids)s')
    found = explain(conn, statement, {'p': params['p'], 'ids': ids})
    assert 'uq_entities_entity_id' in found, found
    assert 'pk_person_details' in found, found
    assert 'Seq Scan on person_details' not in found, found
    assert 'Seq Scan on entities' not in found, found


def test_the_people_with_a_birth_date_are_read_without_a_sequential_scan(planner) -> None:
    conn, params = planner
    statement = BIRTH_DATES_SQL.text.replace(':project', '%(p)s')
    found = explain(conn, statement, {'p': params['p']})
    # the whole project's dates are wanted (a person each, bounded by the people named), so the planner
    # joins by an index of each table (which ones depends on the seed: with the events of L-E in entity_state
    # it is the project index of person_details and ix_entity_state_list); the rule is no sequential scan
    assert 'Seq Scan on person_details' not in found, found
    assert 'Seq Scan on entity_state' not in found, found


@seeded('claims')
def _event_claims(conn: Any, project: uuid.UUID, base: int) -> None:
    """A person's claim (a note, later cleared or not) on one event in seven."""
    conn.execute(
        'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, subject_entity_key, payload) '
        "SELECT %(p)s, 'human', 'human', 'entity_note_set', 'entity', %(base)s + g, "
        '\'{"note": null}\'::jsonb FROM generate_series(1, %(n)s, 7) g',
        {'p': project, 'base': base + EVENT_KEYS, 'n': EVENTS},
    )


def test_e1_the_pinned_events_of_a_window_read_the_claim_entity_and_match_indexes(planner) -> None:
    conn, base = planner
    params = {**base, 'keys': list(range(EVENT_KEYS + 2_000, EVENT_KEYS + 2_300))}
    found = explain(conn, PINNED_SQL.text.replace(':keys', '%(keys)s'), params)
    for table, index in (
        ('claims', 'ix_claims_entity'),
        ('entity_state', 'pk_entity_state'),
        ('calendar_matches', 'ix_calendar_matches_event_entity_key'),
        ('memory_details', 'ix_memory_details_event'),
    ):
        assert index in found, f'{index} is not used:\n{found}'
        assert f'Seq Scan on {table}' not in found, found


def test_e2_the_events_a_memory_names_are_found_and_nulled_by_the_event_index(planner) -> None:
    """FX4: the pin reads the memories of the events by ``ix_memory_details_event``; so does the ``SET NULL`` the
    delete of an event runs (the statement PostgreSQL's foreign key trigger issues)."""
    conn, base = planner
    keys = list(range(EVENT_KEYS + 2_000, EVENT_KEYS + 2_300))
    pin = explain(conn, PINNED_SQL.text.replace(':keys', '%(keys)s'), {**base, 'keys': keys})
    assert 'Index Scan using ix_memory_details_event' in pin or 'ix_memory_details_event' in pin, (
        pin
    )
    probe = explain(
        conn,
        'UPDATE memory_details SET event_entity_key = NULL WHERE event_entity_key = %(key)s',
        {'key': EVENT_KEYS + 2_001},
    )
    assert 'ix_memory_details_event' in probe, probe
    assert 'Seq Scan on memory_details' not in probe, probe


MEMORIES = 20_000
MEMORY_KEYS = 300_000
"""The memories' entity keys start above the events' (EVENT_KEYS + EVENTS)."""
MEMBERS = 12
PHOTO_CLAIMS = 200_000
CATALOGUE_KINDS = (
    "(ARRAY['calendar','birthday','holiday','trip','event','on_this_day'])[1 + mod(g, 6)]"
)


@seeded('entities')
def _memory_entities(conn: Any, project: uuid.UUID, base: int) -> None:
    """20,000 memories (L-M1b's twin read and clean-up)."""
    conn.execute(
        'INSERT INTO entities (entity_key, project_id, kind) '
        "OVERRIDING SYSTEM VALUE SELECT %(base)s + g, %(p)s, 'memory' FROM generate_series(1, %(n)s) g",
        {'p': project, 'base': base + MEMORY_KEYS, 'n': MEMORIES},
    )


@seeded('entity_state')
def _memory_states(conn: Any, project: uuid.UUID, base: int) -> None:
    """Most memories suggested, one in five saved, one in ten dismissed."""
    conn.execute(
        'INSERT INTO entity_state (entity_key, project_id, kind, state, revision, updated_at) '
        "SELECT %(base)s + g, %(p)s, 'memory', CASE WHEN mod(g, 5) = 0 THEN 'saved' "
        "WHEN mod(g, 10) = 1 THEN 'dismissed' ELSE 'suggested' END, 0, now() "
        'FROM generate_series(1, %(n)s) g',
        {'p': project, 'base': base + MEMORY_KEYS, 'n': MEMORIES},
    )


@seeded('memory_details')
def _memory_details(conn: Any, project: uuid.UUID, base: int) -> None:
    """Memories of the six kinds over twenty years, one every ~9 hours, built a day to a year ago."""
    conn.execute(
        'INSERT INTO memory_details (entity_key, project_id, kind, period_start, period_end, score, '
        'title_source, reasons, generator_version, analyser_id, built_at) '
        f"SELECT %(base)s + g, %(p)s, {CATALOGUE_KINDS}, DATE '2006-01-01' + g / 3, "
        "DATE '2006-01-01' + g / 3 + mod(g, 5), 1.0, 'template', "
        "jsonb_build_object('subject', 'kind:' || g, 'items', '[]'::jsonb), 'memories/1', 1, "
        'now() - make_interval(days => 1 + mod(g, 365)) FROM generate_series(1, %(n)s) g',
        {'p': project, 'base': base + MEMORY_KEYS, 'n': MEMORIES},
    )


@seeded('memory_details')
def _memory_events(conn: Any, project: uuid.UUID, base: int) -> None:
    """Every trip and event memory names an event (revision 0029's ``event_entity_key``); the others stay null."""
    conn.execute(
        'UPDATE memory_details SET event_entity_key = %(base)s + %(events)s + (entity_key - %(first)s) '
        "WHERE project_id = %(p)s AND kind IN ('trip', 'event')",
        {'p': project, 'base': base, 'events': EVENT_KEYS, 'first': base + MEMORY_KEYS},
    )


@seeded('memory_member_details')
def _memory_members(conn: Any, project: uuid.UUID, base: int) -> None:
    """Twelve photos each."""
    conn.execute(
        'INSERT INTO memory_member_details (entity_key, project_id, photo_key, chapter_idx, position, '
        "role, reasons) SELECT %(base)s + g, %(p)s, %(base)s + g * 20 + i, 0, i, 'member', '[]'::jsonb "
        'FROM generate_series(1, %(n)s) g CROSS JOIN generate_series(1, %(m)s) i',
        {'p': project, 'base': base + MEMORY_KEYS, 'n': MEMORIES, 'm': MEMBERS},
    )


@seeded('claims')
def _claims(conn: Any, project: uuid.UUID, base: int) -> None:
    """200,000 claims on photos, and a claim on one memory in seven."""
    conn.execute(
        'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, photo_key) '
        "SELECT %(p)s, 'human', 'p', 'photo_favourite_set', 'photo', %(base)s + g "
        'FROM generate_series(1, %(n)s) g',
        {'p': project, 'base': base, 'n': PHOTO_CLAIMS},
    )
    conn.execute(
        'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, subject_entity_key) '
        "SELECT %(p)s, 'human', 'p', 'entity_named', 'entity', %(base)s + g "
        'FROM generate_series(1, %(n)s, 7) g',
        {'p': project, 'base': base + MEMORY_KEYS, 'n': MEMORIES},
    )


@seeded('renders')
def _renders(conn: Any, project: uuid.UUID, base: int) -> None:
    """A render of one memory in fifty."""
    conn.execute(
        'INSERT INTO renders (project_id, memory_entity_key, timeline, preset, n_photos, status) '
        "SELECT %(p)s, %(base)s + g, '{}'::jsonb, 'landscape_1080p', 12, 'done' "
        'FROM generate_series(1, %(n)s, 50) g',
        {'p': project, 'base': base + MEMORY_KEYS, 'n': MEMORIES},
    )


@seeded('memory_surfaced')
def _surfaced(conn: Any, project: uuid.UUID, base: int) -> None:
    """Three memories surfaced a day for a year."""
    conn.execute(
        'INSERT INTO memory_surfaced (project_id, surfaced_on, entity_key, slot, reason) '
        "SELECT %(p)s, CURRENT_DATE - g / 3, %(base)s + g * 13, mod(g, 3), 'new' "
        'FROM generate_series(1, 1095) g',
        {'p': project, 'base': base + MEMORY_KEYS},
    )


def _bound(statement: str) -> str:
    for name in ('project', 'kinds', 'present', 'built_before', 'surfaced_after', 'after', 'limit',
                 'superseded', 'keys', 'lo', 'hi', 'kind'):  # fmt: skip
        statement = statement.replace(f':{name}', f'%({name})s')
    return statement


def test_c1_c3_the_twin_read_and_the_clean_up_probe_by_key(planner) -> None:
    """L-M1b: the twin read (C1) bounds the period by ``ix_memory_details_period``; the clean-up's lock (C2)
    and delete (C3) probe claims, renders and the surfaced days by the memory's key. None reads
    ``membership_state``, ``photo_state`` or ``claims`` whole."""
    conn, base = planner
    terms = {
        'project': base['p'],
        'kinds': ['trip', 'event', 'on_this_day'],
        'present': [f'kind:{g}' for g in range(1, 2_000)],
        'built_before': '2026-11-13T00:00:00+00:00',
        'surfaced_after': '2026-11-13',
        'superseded': list(range(MEMORY_KEYS + 1, MEMORY_KEYS + 40)),
    }
    twins = explain(
        conn,
        _bound(EARLIER_SETS_SQL.text),
        {
            'project': base['p'],
            'kinds': ['calendar', 'birthday'],
            'lo': '2016-06-01',
            'hi': '2016-06-30',
        },
    )
    assert 'ix_memory_details_period' in twins, twins
    lock = explain(conn, _bound(LOCK_CLEANABLE_SQL.text), {**terms, 'after': 0, 'limit': 200})
    keys = list(range(MEMORY_KEYS + 1, MEMORY_KEYS + 201))
    delete = explain(conn, _bound(DELETE_CLEANABLE_SQL.text), {**terms, 'keys': keys})
    for found in (lock, delete):
        assert 'ix_claims_entity' in found, found
        assert 'ix_renders_memory' in found, found
        assert 'ix_memory_surfaced_entity' in found or 'pk_memory_surfaced' in found, found
    for found in (twins, lock, delete):
        for table in ('membership_state', 'photo_state', 'claims', 'memory_member_details'):
            assert f'Seq Scan on {table}' not in found, found


def test_h1_the_picks_other_memories_hold_of_a_pool_are_found_by_the_photo_index(planner) -> None:
    """The plan of a memory reads which of its pool's photos other stored memories hold as picks (an
    aggregate yields them, a cover is not reused): ``ix_memory_member_details_photo`` finds them by photo key,
    ``memory_details`` and ``entity_state`` are read by their primary keys, no table whole."""
    conn, base = planner
    keys = list(range(MEMORY_KEYS + 21, MEMORY_KEYS + 21 + 500))
    found = explain(conn, _bound(HELD_BY_PHOTOS_SQL.text), {'project': base['p'], 'keys': keys})
    assert 'ix_memory_member_details_photo' in found, found
    for table in ('memory_member_details', 'memory_details', 'entity_state'):
        assert f'Seq Scan on {table}' not in found, found


def test_o1_the_orphans_of_a_kind_read_the_period_index_and_probe_claims_and_renders_by_key(
    planner,
) -> None:
    """The reconcile of a rebuild: the stored memories of one kind whose subject no candidate carries. Most
    subjects are present (a few memories are orphans); the project's memories are read by
    ``ix_memory_details_period``, their claims and renders by the memory's key, never whole."""
    conn, base = planner
    present = [f'kind:{g}' for g in range(1, MEMORIES + 1) if g % 6 == 4 and g % 400 != 4]
    # The neighbour holds as many rows as the project, so a sequential scan of the 40,000 memories is as cheap as
    # the index read of the project's 20,000 and the planner takes it; with the scan off the plan shows what
    # serves the project's range once other projects hold the table (the precedent: test_sidecar_marks_plans).
    conn.execute('SET enable_seqscan = off')
    try:
        found = explain(
            conn,
            _bound(ORPHANS_SQL.text),
            {'project': base['p'], 'kind': 'event', 'present': present},
        )
    finally:
        conn.execute('RESET enable_seqscan')
    assert 'ix_memory_details_period' in found, found
    assert 'ix_claims_entity' in found, found
    assert 'ix_renders_memory' in found, found
    for table in ('membership_state', 'photo_state', 'claims', 'renders', 'memory_member_details'):
        assert f'Seq Scan on {table}' not in found, found


def test_o2_the_twin_marks_probe_the_named_memories_by_key(planner) -> None:
    """Which of two twins stays: a few memories named by key; their claims, renders and surfaced days are
    probed by the memory's key, none of the tables is read whole."""
    conn, base = planner
    keys = list(range(MEMORY_KEYS + 1, MEMORY_KEYS + 41))
    found = explain(conn, _bound(TWIN_MARKS_SQL.text), {'project': base['p'], 'keys': keys})
    assert 'ix_claims_entity' in found, found
    assert 'ix_renders_memory' in found, found
    assert 'ix_memory_surfaced_entity' in found or 'pk_memory_surfaced' in found, found
    for table in ('claims', 'renders', 'memory_surfaced', 'memory_details'):
        assert f'Seq Scan on {table}' not in found, found


SURFACED_DAYS = 7_300
"""Twenty years of three picks a day."""


@seeded('memory_surfaced')
def _daily_picks(conn: Any, project: uuid.UUID, base: int) -> None:
    """Three memories shown a day for twenty years (L-M2's reads of the picks of a day and of the last days)."""
    conn.execute(
        'INSERT INTO memory_surfaced (project_id, surfaced_on, entity_key, slot, reason) '
        "SELECT %(p)s, CURRENT_DATE - g / 3, %(base)s + 1 + mod(g, %(n)s), mod(g, 3), 'new' "
        'FROM generate_series(1, %(rows)s) g',
        {'p': project, 'base': base + MEMORY_KEYS, 'n': MEMORIES, 'rows': SURFACED_DAYS * 3},
    )


@seeded('membership_state')
def _memory_membership(conn: Any, project: uuid.UUID, base: int) -> None:
    """The folded members of the memories: the photos of ``memory_member_details``."""
    conn.execute(
        'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, source) '
        "SELECT %(base)s + g, %(p)s, 'photo', %(base)s + g * 20 + i, 'machine' "
        'FROM generate_series(1, %(n)s) g CROSS JOIN generate_series(1, %(m)s) i',
        {'p': project, 'base': base + MEMORY_KEYS, 'n': MEMORIES, 'm': MEMBERS},
    )


def _named(statement: str) -> str:
    """The statement with psycopg's ``%(name)s`` for each ``:name`` (the statements hold no ``::``)."""
    return re.sub(r':([a-z_]+)', r'%(\1)s', statement)


def test_t1_t2_t3_the_picks_of_a_day_the_recent_ones_and_the_last_day_of_a_memory_use_their_indexes(
    planner,
) -> None:
    """L-M2: the picks of a day (T1) and of the days after a date (T2) walk the primary key of
    ``memory_surfaced``; when a memory was last shown (T3) probes ``ix_memory_surfaced_entity`` by key; none reads
    the table whole."""
    conn, base = planner
    project = base['p']
    t1 = explain(
        conn,
        _named(PICKS_OF_DAYS_SQL.text),
        {'project': project, 'days': [str(__import__('datetime').date.today())]},
    )
    t2 = explain(conn, _named(RECENT_SQL.text), {'project': project, 'since': '2999-01-01'})
    keys = list(range(MEMORY_KEYS + 1, MEMORY_KEYS + 501))
    t3 = explain(conn, _named(LAST_SURFACED_SQL.text), {'project': project, 'keys': keys})
    assert 'pk_memory_surfaced' in t1, t1
    assert 'pk_memory_surfaced' in t2, t2
    assert 'ix_memory_surfaced_entity' in t3, t3
    for found in (t1, t2, t3):
        assert 'Seq Scan on memory_surfaced' not in found, found


def test_the_candidate_page_walks_the_period_index_and_probes_the_members_by_entity(
    planner,
) -> None:
    """L-M2: the pick's walk over the catalogue reads ``ix_memory_details_period`` in keyset pages and probes
    ``membership_state`` once per memory (``LIMIT 1``); no table of the memories is read whole."""
    conn, base = planner
    statement = _named(candidate_sql(['NOT s.hidden']))
    found = explain(
        conn,
        statement,
        {
            'project': base['p'],
            'excluded': list(range(MEMORY_KEYS + 1, MEMORY_KEYS + 91)),
            'excluded_persons': [9_000_001, 9_000_002],
            'after_start': '2015-06-01',
            'after_key': MEMORY_KEYS + 5_000,
            'limit': 500,
        },
    )
    assert 'ix_memory_details_period' in found, found
    for table in ('memory_details', 'entity_state', 'membership_state'):
        assert f'Seq Scan on {table}' not in found, found


def test_the_photos_of_the_memories_and_the_open_use_the_primary_keys(planner) -> None:
    """L-M2: the photo sets of the picks read ``memory_member_details`` by its primary key; the open finds the
    memory by its wire id (``uq_entities_entity_id``) and the day's row by the primary key."""
    conn, base = planner
    keys = list(range(MEMORY_KEYS + 1, MEMORY_KEYS + 25))
    sets = explain(conn, _named(PHOTO_SETS_SQL.text), {'project': base['p'], 'keys': keys})
    assert 'pk_memory_member_details' in sets, sets
    assert 'Seq Scan on memory_member_details' not in sets, sets
    memory_id = conn.execute(
        'SELECT entity_id FROM entities WHERE project_id = %(p)s AND entity_key = %(k)s',
        {'p': base['p'], 'k': MEMORY_KEYS + 1},
    ).fetchone()[0]
    opened = explain(
        conn,
        _named(OPENED_SQL.text),
        {
            'project': base['p'],
            'memory_id': memory_id,
            'day': '2026-06-20',
            'now': '2026-06-20T12:00:00Z',
        },
    )
    assert 'uq_entities_entity_id' in opened, opened
    assert 'ix_memory_surfaced_entity' in opened or 'pk_memory_surfaced' in opened, opened
    assert 'Seq Scan on memory_surfaced' not in opened, opened


def test_the_cards_of_the_picks_are_read_by_their_primary_keys(planner) -> None:
    """L-M2: the today card reads the memories it serves by key, ``= ANY(keys)``, through the primary keys of
    ``memory_details``, ``entities`` and ``entity_state``."""
    conn, base = planner
    keys = list(range(MEMORY_KEYS + 1, MEMORY_KEYS + 4))
    found = explain(conn, _named(CARDS_BY_KEYS_SQL.text), {'project': base['p'], 'keys': keys})
    for table in ('memory_details', 'entities', 'entity_state'):
        assert f'Seq Scan on {table}' not in found, found
    assert 'pk_memory_details' in found, found


@seeded('memory_details')
def _memory_terms(conn: Any, project: uuid.UUID, base: int) -> None:
    """The stored terms of the score on every memory but one in four (L-M5's decisions read)."""
    conn.execute(
        "UPDATE memory_details SET score_terms = jsonb_build_object('size', 2.0, 'people', 1.0) "
        'WHERE project_id = %(p)s AND entity_key > %(base)s AND entity_key <= %(top)s '
        'AND mod(entity_key, 4) <> 0',
        {'p': project, 'base': base + MEMORY_KEYS, 'top': base + MEMORY_KEYS + MEMORIES},
    )


@seeded('claims')
def _memory_decisions(conn: Any, project: uuid.UUID, base: int) -> None:
    """A ``memory_state_set`` claim for each saved and each dismissed memory (the states of ``_memory_states``)."""
    conn.execute(
        'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, subject_entity_key, payload) '
        "SELECT %(p)s, 'human', 'p', 'memory_state_set', 'entity', %(base)s + g, "
        "jsonb_build_object('state', CASE WHEN mod(g, 5) = 0 THEN 'saved' ELSE 'dismissed' END) "
        'FROM generate_series(1, %(n)s) g WHERE mod(g, 5) = 0 OR mod(g, 10) = 1',
        {'p': project, 'base': base + MEMORY_KEYS, 'n': MEMORIES},
    )


def test_the_ranking_reads_walk_the_entity_list_index_and_probe_the_claims_by_entity(
    planner,
) -> None:
    """L-M5: the decided memories are read in keyset pages by ``ix_entity_state_list`` with the terms from the
    primary key of ``memory_details``, and each page row probes ``ix_claims_entity_fields`` for its newest live
    ``memory_state_set``; the count stops at the bound over the same index. No table is read whole."""
    conn, base = planner
    page = explain(
        conn,
        _named(DECISIONS_SQL.text),
        {'project': base['p'], 'after_count': FIRST_COUNT, 'after_key': -1, 'limit': PAGE},
    )
    later = explain(
        conn,
        _named(DECISIONS_SQL.text),
        {'project': base['p'], 'after_count': 0, 'after_key': MEMORY_KEYS + 5_000, 'limit': PAGE},
    )
    count = explain(conn, _named(COUNT_SQL.text), {'project': base['p'], 'limit': 5_000})
    for found in (page, later):
        assert 'ix_entity_state_list' in found, found
        assert 'ix_claims_entity_fields' in found, found
        assert 'pk_memory_details' in found, found
    assert 'ix_entity_state_list' in count, count
    for found in (page, later, count):
        for table in ('entity_state', 'claims', 'memory_details'):
            assert f'Seq Scan on {table}' not in found, found


def test_the_picks_of_a_day_insert_on_the_primary_key_arbiter(planner) -> None:
    conn, base = planner
    plan = plan_of(
        conn,
        INSERT_SQL,
        {
            'project': base['p'],
            'day': '2026-06-20',
            'keys': [MEMORY_KEYS + 1, MEMORY_KEYS + 2],
            'slots': [1, 2],
            'reasons': ['on_this_day', 'on_this_day'],
            'years': [1, 2],
        },
        project=base['p'],
    )
    assert 'Conflict Arbiter Indexes: pk_memory_surfaced' in plan, plan


def test_the_candidate_page_function_walks_the_period_index(planner) -> None:
    import datetime as dt

    conn, base = planner
    plan = plan_of_call(
        conn,
        lambda s: candidate_page(
            s,
            base['p'],
            excluded=list(range(MEMORY_KEYS + 1, MEMORY_KEYS + 91)),
            excluded_persons=[9_000_001],
            where=['NOT s.hidden'],
            params={},
            after=(dt.date(2015, 6, 1), MEMORY_KEYS + 5_000),
        ),
        project=base['p'],
    )
    assert 'ix_memory_details_period' in plan, plan
    assert 'Seq Scan on memory_details' not in plan, plan
