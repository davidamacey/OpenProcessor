"""Plans of the chapter 9 statements that read an index of revision 0031 (pending the wave run: PostgreSQL 18).

The frame: a project beside a neighbour that holds as many rows, each table loaded by a function registered
with ``@seeded`` (one ``generate_series`` statement per table, with the foreign-key triggers off, the rows
consistent), every table analysed, the planner on its defaults. Every plan runs as the application role
(``_app_plan.app_explain``: under row-level security, as the product runs a statement). The gate runs the
whole file again against a library filled by ``scripts/validation/ch2_seed_rows.py 500000`` (see the card
of the lane that owns the statement). A lane that adds a statement appends a loader for the rows it needs
and one test function that explains the statement and asserts the index it names and no sequential scan
of its table; it edits nothing above its own lines.

Statement PP1 (lane L-PP), the pinned people first, is B9's. Statements J1 (lane L-JB): the claim and the
reaper's rules c and d with the held-queue test, the status counts of the queues page, the stage's open
ledger rows and the narrowed retention delete.
"""

from __future__ import annotations

import datetime as dt
import re
import uuid
from collections.abc import Callable
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _plan_seed import analyse
from _research_seed import make_project
from sqlalchemy.dialects import postgresql

from src.db.repos import jobs, jobs_reaper, library_stage_runs, queue_controls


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


# --- J1: the queues page, the claim and the reaper (lane L-JB) ---------------------------------

JOB_ROWS = 40_000
LEDGER_ROWS = 100_000


@seeded('jobs')
def _jobs(conn: Any, project: uuid.UUID, base: int) -> None:
    """40,000 jobs over three kinds on two queues: one in 50 failed, one in 1,000 still queued, the rest done."""
    conn.execute(
        'INSERT INTO jobs (project_id, kind, queue, status, max_queue_wait, requested_by, queued_at, '
        'finished_at, created_at) '
        "SELECT %(p)s, (ARRAY['library_places','library_render','library_people_assign'])[1 + mod(g, 3)], "
        "(ARRAY['library','media_render','library'])[1 + mod(g, 3)], "
        "CASE WHEN mod(g, 1000) = 0 THEN 'queued' WHEN mod(g, 50) = 0 THEN 'failed' ELSE 'completed' END, "
        "interval '1 hour', CASE WHEN mod(g, 1000) = 0 THEN now() - interval '2 days' END, "
        "CASE WHEN mod(g, 1000) <> 0 THEN now() - g * interval '1 minute' END, "
        "now() - g * interval '1 minute' FROM generate_series(1, %(n)s) g",
        {'p': project, 'n': JOB_ROWS},
    )


@seeded('analysis_ledger')
def _ledger(conn: Any, project: uuid.UUID, base: int) -> None:
    """100,000 photos with a ``geocoder`` row: one in 100 pending, one in 150 failed, the rest done."""
    conn.execute(
        'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
        "SELECT %(base)s + g, %(p)s, 'geocoder', 1, "
        "CASE WHEN mod(g, 100) = 0 THEN 'pending' WHEN mod(g, 150) = 0 THEN 'failed' ELSE 'done' END "
        'FROM generate_series(1, %(n)s) g',
        {'p': project, 'base': base, 'n': LEDGER_ROWS},
    )


def _named(statement: Any) -> str:
    """A SQLAlchemy ``text`` as the driver's ``%(name)s`` style."""
    return re.sub(r'(?<![:\w]):(\w+)', r'%(\1)s', statement.text)


def test_j1_the_status_counts_use_the_project_and_kind_index(planner) -> None:
    conn, params = planner
    kinds = ['library_places', 'library_render', 'library_people_assign']
    named = {**params, 'project': params['p'], 'kinds': kinds, 'statuses': ['queued', 'failed']}
    assert_plan(conn, named, _named(queue_controls._COUNTS), 'jobs', 'ix_jobs_project_recent')


def test_j1_the_open_ledger_rows_of_a_stage_use_the_open_index(planner) -> None:
    conn, params = planner
    named = {**params, 'project': params['p'], 'kinds': ['geocoder']}
    assert_plan(
        conn, named, _named(library_stage_runs._OPEN), 'analysis_ledger', 'ix_analysis_ledger_open'
    )


def test_j1_the_claim_reads_the_row_by_key_and_the_hold_by_its_key(planner) -> None:
    conn, params = planner
    named = {**params, 'id': uuid.uuid4(), 'owner': 'w:1', 'ttl': 60, 'exempt': ['library_erasure']}
    found = explain(conn, _named(jobs._CLAIM), named, project=params['p'])
    assert 'jobs_pkey' in found, found
    assert 'queue_controls' in found, found
    assert 'Seq Scan on jobs' not in found, found


@pytest.mark.parametrize('rule', ['_SELECT_UNDISPATCHED', '_FAIL_QUEUE_WAIT'])
def test_j1_the_reaper_rules_c_and_d_read_the_queued_index(planner, rule: str) -> None:
    conn, params = planner
    named = {**params, 'after': 120, 'batch': 200, 'exempt': ['library_erasure']}
    rows = app_explain(conn, 'EXPLAIN ' + _named(getattr(jobs_reaper, rule)), named, project=None)
    found = '\n'.join(r[0] for r in rows.fetchall())  # the reaper runs in deployment scope
    assert 'ix_jobs_queued' in found, found
    assert 'Seq Scan on jobs' not in found, found


def test_j1_clear_failed_reads_the_project_and_kind_index(planner) -> None:
    conn, params = planner
    ids = jobs_reaper.oldest_terminal_ids(
        [],
        dt.timedelta(0),
        200,
        project_id=params['p'],
        kinds=['library_places', 'library_people_assign'],
        statuses=['failed'],
    )
    statement = str(
        ids.compile(dialect=postgresql.dialect(), compile_kwargs={'literal_binds': True})
    )
    found = explain(conn, statement, {}, project=params['p'])
    assert 'ix_jobs_project_recent' in found, found
    assert 'Seq Scan on jobs' not in found, found
