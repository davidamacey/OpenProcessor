"""Plans of the chapter 8 statements that read an index of revision 0024 (pending the wave run: PostgreSQL 18).

The frame: a project beside a neighbour that holds as many rows, each table loaded by a function registered
with ``@seeded`` (one ``generate_series`` statement per table, with the foreign-key triggers off, the rows
consistent), every table analysed, the planner on its defaults. A lane that adds a statement appends a loader
for the rows it needs and one test function that explains the statement and asserts the index it names and no
sequential scan of its table; it edits nothing above its own lines.

Statement P1 (lanes L-P, L-M2), the birthdays of a day, is B8's.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from typing import Any

import psycopg
import pytest
from _plan_seed import analyse
from _research_seed import make_project

from src.db.repos.library_events import PINNED_SQL
from src.db.repos.library_occasion_reads import BIRTH_DATES_SQL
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
    rows = conn.execute('EXPLAIN ' + statement, params)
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


@pytest.fixture(scope='module')
def planner(pg):
    """``(connection, params)``: a project beside a neighbour that holds as many rows."""
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = make_project(conn, f'm8-{uuid.uuid4().hex[:8]}')
        other = make_project(conn, f'm8-{uuid.uuid4().hex[:8]}')
        conn.execute('SET session_replication_role = replica')
        for _table, loader in SEEDED:
            loader(conn, project, 0)
            loader(conn, other, 1_000_000)
        conn.execute('RESET session_replication_role')
        analyse(conn, *sorted({table for table, _ in SEEDED}))
        yield conn, {'p': project, 'month': 3, 'day': 14}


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
    ):
        assert index in found, f'{index} is not used:\n{found}'
        assert f'Seq Scan on {table}' not in found, found
