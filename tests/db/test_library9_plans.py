"""Plans of the chapter 9 statements that read an index of revision 0031 (pending the wave run: PostgreSQL 18).

The frame: a project beside a neighbour that holds as many rows, each table loaded by a function registered
with ``@seeded`` (one ``generate_series`` statement per table, with the foreign-key triggers off, the rows
consistent), every table analysed, the planner on its defaults. Every plan runs as the application role
(``_app_plan.app_explain``: under row-level security, as the product runs a statement). The gate runs the
whole file again against a library filled by ``scripts/validation/ch2_seed_rows.py 500000`` (see the card
of the lane that owns the statement). A lane that adds a statement appends a loader for the rows it needs
and one test function that explains the statement and asserts the index it names and no sequential scan
of its table; it edits nothing above its own lines.

Statement PP1 (lane L-PP), the pinned people first, is planned twice: its shape on the frame's 30,000 people (B9),
and the statement the people list sends (``reads.pinned_people_statement``) on the library of ``seed_people``.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Callable
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _library_people_seed import seed_people
from _plan_seed import analyse
from _research_seed import make_project

from src.db.repos import library_people_reads as reads


pytestmark = pytest.mark.db

PERSONS = 30_000
PINNED_EVERY = 300
"""One person in 300 is pinned: a library pins a handful of people, not a tenth of them."""
SEEDED: list[tuple[str, Callable[[Any, uuid.UUID, int], None]]] = []
"""``(table, loader)``: ``loader(conn, project, base)`` writes the project's rows, keys above ``base``."""


def seeded(table: str) -> Callable[[Callable[[Any, uuid.UUID, int], None]], Callable[..., None]]:
    def register(loader: Callable[[Any, uuid.UUID, int], None]) -> Callable[..., None]:
        SEEDED.append((table, loader))
        return loader

    return register


def explain(conn: Any, statement: str, params: dict[str, Any], *, project: uuid.UUID) -> str:
    rows = app_explain(conn, 'EXPLAIN ' + statement, params, project=project)
    return '\n'.join(r[0] for r in rows.fetchall())


def assert_plan(conn: Any, params: dict[str, Any], statement: str, table: str, index: str) -> None:
    found = explain(conn, statement, params, project=params['p'])
    assert index in found, f'{index} is not used:\n{found}'
    assert f'Seq Scan on {table}' not in found, found
    assert f'Parallel Seq Scan on {table}' not in found, found


@seeded('person_details')
def _persons(conn: Any, project: uuid.UUID, base: int) -> None:
    """30,000 people with a birth date; one in 300 is pinned, the pin times spread over a year."""
    conn.execute(
        'INSERT INTO person_details (entity_key, project_id, birth_month, birth_day, pinned_at) '
        'SELECT %(base)s + g, %(p)s, 1 + mod(g, 12), 1 + mod(g, 28), '
        "CASE WHEN mod(g, %(every)s) = 0 THEN now() - g * interval '17 minutes' END "
        'FROM generate_series(1, %(n)s) g',
        {'p': project, 'base': base, 'n': PERSONS, 'every': PINNED_EVERY},
    )


@pytest.fixture(scope='module')
def planner(pg):
    """``(connection, params)``: a project beside a neighbour that holds as many rows."""
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = make_project(conn, f'l9-{uuid.uuid4().hex[:8]}')
        other = make_project(conn, f'l9-{uuid.uuid4().hex[:8]}')
        conn.execute('SET session_replication_role = replica')
        for _table, loader in SEEDED:
            loader(conn, project, 0)
            loader(conn, other, 1_000_000)
        conn.execute('RESET session_replication_role')
        analyse(conn, *sorted({table for table, _ in SEEDED}))
        yield conn, {'p': project}


PINNED_PEOPLE = (
    'SELECT d.entity_key, d.pinned_at FROM person_details d '
    'WHERE d.project_id = %(p)s AND d.pinned_at IS NOT NULL ORDER BY d.pinned_at'
)
"""The shape of the read the people list makes for the pinned people (lane L-PP's statement names the same
predicate and order, so it reads ``ix_person_details_pinned``)."""


def test_pp1_the_pinned_people_use_the_pinned_index(planner) -> None:
    conn, params = planner
    assert_plan(conn, params, PINNED_PEOPLE, 'person_details', 'ix_person_details_pinned')


# --- lane L-PP: what waits for the person (the library of ``seed_people``) -----------------------------


def _psycopg(statement: Any) -> str:
    return re.sub(r'(?<!:):(\w+)', r'%(\1)s', str(statement))


@pytest.fixture(scope='module')
def people_planner(pg):
    """``(connection, params)``: the 100,000-face library of ``seed_people``, 2,000 people, beside a
    neighbour of 200,000 photos."""
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        people = seed_people(conn, app_role=pg.settings.user('app'))
        conn.execute(
            'INSERT INTO person_details (entity_key, project_id, pinned_at) '
            'SELECT entity_key, project_id, CASE WHEN entity_key % 100 = 0 THEN now() END '
            "FROM entities WHERE kind = 'person' ON CONFLICT DO NOTHING"
        )
        conn.execute('ANALYZE person_details')
        yield (
            conn,
            {
                'p': people.project,
                'states': list(reads.OWNING),
                'review_states': list(reads.SUGGESTED),
                'cap': 10_001,
            },
        )


def _assert_bounded(plan: str, *, probes: str) -> None:
    assert probes in plan, f'{probes} is not used:\n{plan}'
    assert 'Seq Scan on entity_state' not in plan, plan
    assert 'Limit' in plan, f'the count does not stop at its cap:\n{plan}'


def test_the_unnamed_people_count_uses_the_people_list_index(people_planner) -> None:
    conn, params = people_planner
    statement = _psycopg(reads.people_total_statement(include_hidden=False, named=False))
    _assert_bounded(
        explain(conn, statement, params, project=params['p']), probes='ix_entity_state_list'
    )


def test_the_review_faces_count_probes_each_person_by_its_key_and_stops_at_the_cap(
    people_planner,
) -> None:
    """No index leads with ``person_state``: the count reads the project's faces and stops at its cap
    (and at its time budget), as the unassigned count does."""
    conn, params = people_planner
    statement = _psycopg(reads.review_faces_statement())
    _assert_bounded(explain(conn, statement, params, project=params['p']), probes='pk_entity_state')


def test_the_unassigned_faces_count_stops_at_its_cap(people_planner) -> None:
    conn, params = people_planner
    plan = explain(conn, _psycopg(reads._FACES_UNASSIGNED), params, project=params['p'])
    assert 'uq_faces_face_id' in plan or 'pk_face_state' in plan, plan
    assert 'Limit' in plan, plan


def test_the_review_person_walks_the_people_list_in_order_and_probes_each_person(
    people_planner,
) -> None:
    conn, params = people_planner
    plan = explain(conn, _psycopg(reads.review_person_statement()), params, project=params['p'])
    assert 'ix_entity_state_list' in plan, plan
    assert 'ix_face_state_person_entity_key' in plan, plan
    assert 'Seq Scan on entity_state' not in plan, plan


def test_the_faces_held_count_of_a_purge_reads_the_face_indexes_only(people_planner) -> None:
    conn, params = people_planner
    plan = explain(conn, _psycopg(reads._FACES_HELD), params, project=params['p'])
    assert 'uq_faces_face_id' in plan, plan
    assert 'ix_faces_photo_key' in plan, plan
    assert 'Seq Scan on faces' not in plan, plan


def test_pp1_the_pinned_block_of_the_people_list_reads_the_pinned_index_and_each_person_by_key(
    people_planner,
) -> None:
    conn, params = people_planner
    statement = _psycopg(reads.pinned_people_statement(include_hidden=False, named=None))
    plan = explain(conn, statement, {**params, 'pinned_max': reads.PINNED_MAX}, project=params['p'])
    assert 'ix_person_details_pinned' in plan, plan
    assert 'pk_entity_state' in plan, plan
    assert 'Seq Scan on entity_state' not in plan, plan
    assert 'Seq Scan on person_details' not in plan, plan
