"""Plans of chapter 9's library statements (pending the wave run: needs PostgreSQL 18).

Two frames share this file. Statements that read an index of revision 0031 use the ``planner`` frame: a
project beside a neighbour that holds as many rows, each table loaded by a function registered with
``@seeded`` (one ``generate_series`` statement per table, with the foreign-key triggers off, the rows
consistent), every table analysed, the planner on its defaults. A lane that adds such a statement appends a
loader for the rows it needs and one test function that explains the statement and asserts the index it names
and no sequential scan of its table; it edits nothing above its own lines. Statement PP1 (lane L-PP), the
pinned people first, is B9's.

Statements the library query builder compiles use the ``library_planner`` frame: each is the one the builder
compiles (``query.build``), never a copy. When ``OP_CH2_SEED_PROJECT`` names a project the plans are read
against it (the gate fills it with 500,000 photos); otherwise ``_library_query_seed`` builds a library of
100,000.

Every plan runs as the application role (``_app_plan.app_explain``: under row-level security, as the product
runs a statement).
"""

from __future__ import annotations

import os
import re
import uuid
from collections.abc import Callable
from typing import Any

import _library_query_seed as seed
import psycopg
import pytest
from _app_plan import app_explain
from _plan_seed import analyse
from _research_seed import make_project
from _storage_seed import analyser

from src.db.queries.library_filter import LibraryScope
from src.domain.library_filter import LibraryFilterSpec
from src.services.library import query


pytestmark = pytest.mark.db

SEED_PROJECT = os.environ.get('OP_CH2_SEED_PROJECT', '')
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


@pytest.fixture(scope='module')
def library_planner(pg):
    """``(connection, project)``: the harness project of the gate, or a library of our own."""
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        if SEED_PROJECT:
            row = conn.execute(
                'SELECT id FROM projects WHERE slug = %s', (SEED_PROJECT,)
            ).fetchone()
            assert row, f'OP_CH2_SEED_PROJECT names no project: {SEED_PROJECT}'
            project = row[0]
        else:
            project = seed.seed_library_query(conn)
        yield conn, project


def _psycopg(sql: str) -> str:
    return re.sub(r'(?<!:):(\w+)', r'%(\1)s', sql)


def _explain(conn: Any, sql: str, params: dict[str, Any]) -> str:
    plan = app_explain(conn, 'EXPLAIN ' + _psycopg(sql), params)
    return '\n'.join(r[0] for r in plan.fetchall())


def test_a_size_range_walks_the_timeline_index_and_probes_photos_by_key(library_planner) -> None:
    conn, project = library_planner
    scope = LibraryScope(project_id=project, location_policy='store')
    built = query.build(
        scope, query.ListSpec(LibraryFilterSpec(size_min_bytes=1_000_000, size_max_bytes=4_000_000))
    )
    sql, params = built.statement('v', None, 201)
    plan = _explain(conn, sql, params)
    assert 'ix_photo_state_taken' in plan, plan
    assert 'Seq Scan on photo_state' not in plan, plan
    assert 'Seq Scan on photos' not in plan, plan
    assert re.search(r'photos_pkey|pk_photos', plan), plan


UTILITY_MEANINGS = 10
UTILITY_MEMBER_EVERY = 20
"""One photo in 20 is a member of each utility meaning (the shape ``test_meanings_plans`` seeds)."""


def _rule_plan(conn: Any, project: Any, field: str, value: bool) -> str:
    rule = {'match': 'all', 'rules': [{'field': field, 'op': 'is', 'value': value}]}
    scope = LibraryScope(project_id=project, location_policy='store')
    built = query.build(scope, query.ListSpec(LibraryFilterSpec(), rule=rule))
    sql, params = built.statement('v', None, 201)
    return _explain(conn, sql, params)


def _assert_probes_by_index(plan: str, index: str) -> None:
    assert re.search(index, plan), plan
    assert 'Seq Scan on photo_state' not in plan, plan
    assert 'Seq Scan on membership_state' not in plan, plan


@pytest.mark.parametrize('value', [True, False])
def test_not_in_album_probes_the_photos_memberships_by_the_subject_index(
    library_planner, value: bool
) -> None:
    conn, project = library_planner
    plan = _rule_plan(conn, project, 'not_in_album', value)
    assert 'ix_photo_state_taken' in plan, plan
    _assert_probes_by_index(plan, 'ix_membership_state_subject')


@pytest.mark.parametrize('value', [True, False])
def test_has_keyword_probes_the_photos_memberships_by_the_subject_index(
    library_planner, value: bool
) -> None:
    conn, project = library_planner
    plan = _rule_plan(conn, project, 'has_keyword', value)
    assert 'ix_photo_state_taken' in plan, plan
    _assert_probes_by_index(plan, 'ix_membership_state_subject')


@pytest.fixture(scope='module')
def utility_library(pg):
    """``(connection, project)``: a library of 100,000 photos holding ten active utility meanings."""
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = seed.seed_library_query(conn)
        det = analyser(conn, 'meanings', 'meaning_set', '1')
        with seed.seed.unchecked_loading(conn):
            conn.execute(
                'INSERT INTO entities (project_id, kind, analyser_id) '
                "SELECT %s, 'meaning', %s FROM generate_series(1, %s)",
                (project, det, UTILITY_MEANINGS),
            )
            conn.execute(
                'INSERT INTO entity_state (entity_key, project_id, kind, name, name_key, state, '
                'member_count, revision, updated_at) SELECT entity_key, project_id, kind, '
                "'m' || entity_key, 'm' || entity_key, 'active', 0, 1, now() FROM entities "
                "WHERE project_id = %s AND kind = 'meaning'",
                (project,),
            )
            conn.execute(
                'INSERT INTO meaning_details (entity_key, project_id, meaning_kind, mode, active, '
                "document_revision) SELECT entity_key, project_id, 'utility', 'photo', true, 1 "
                "FROM entities WHERE project_id = %s AND kind = 'meaning'",
                (project,),
            )
            conn.execute(
                'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, '
                "source, weight) SELECT m.entity_key, p.project_id, 'photo', p.photo_key, 'machine', 0.9 "
                'FROM (SELECT entity_key, row_number() OVER (ORDER BY entity_key) AS i FROM entities '
                "WHERE project_id = %s AND kind = 'meaning') m "
                'JOIN photos p ON p.project_id = %s AND (p.photo_key + m.i) %% %s = 0',
                (project, project, UTILITY_MEMBER_EVERY),
            )
        analyse(conn, 'entity_state', 'meaning_details', 'membership_state')
        yield conn, project


@pytest.mark.parametrize('value', [True, False])
def test_utility_probes_the_photos_memberships_by_the_subject_index(
    utility_library, value: bool
) -> None:
    conn, project = utility_library
    plan = _rule_plan(conn, project, 'utility', value)
    assert 'ix_photo_state_taken' in plan, plan
    _assert_probes_by_index(plan, 'ix_membership_state_subject|pk_membership_state')
