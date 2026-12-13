"""Plans of the people service's reads and writes (pending the wave run: PostgreSQL 18, 300,000 faces).

Each case explains the statement ``src/db/repos/person_faces.py`` sends (read from the module, so a
changed query is the one planned) against the library ``_library_people_seed`` builds: 100,000 faces
with states and edges beside a neighbour's 200,000, and a ``face_grouping`` ledger row on every photo,
one in a hundred ``pending``, among more than a million ``done`` rows. Each names the index it must use
and no plan holds a sequential scan of its large table; the work list reads the open rows through the
partial ``ix_analysis_ledger_open`` (``state <> 'done'``), so the done rows are never read. The planner
keeps its defaults.
"""

from __future__ import annotations

import re
from typing import Any

import _library_people_seed as seed
import psycopg
import pytest
from _app_plan import APP_ROLE, app_explain, scanned
from _people_handle import PEOPLE_TABLES, people_from_handle, people_handle
from fixtures.seed_cache import Seed, seed_handle

from src.db.repos import person_faces as repo
from src.db.repos.vector_stream import vectors_by_keys_sql


pytestmark = pytest.mark.db


def _psycopg(statement: Any) -> str:
    """The text of a bound ``text()`` statement with psycopg placeholders."""
    return re.sub(r'(?<!:):(\w+)', r'%(\1)s', str(statement))


# (case, index that must appear, large tables never scanned, statement)
CASES: tuple[tuple[str, str, tuple[str, ...], str], ...] = (
    ('face count', 'ix_faces_project_key', ('faces',), _psycopg(repo._COUNT_FACES)),
    ('grouping faces', 'ix_faces_project_key', ('faces',), _psycopg(repo._FACES)),
    ('faces of photos', 'ix_faces_photo_key', ('faces',), _psycopg(repo._FACES_OF_PHOTOS)),
    ('faces by key', 'pk_faces', ('faces',), _psycopg(repo._FACES_BY_KEY)),
    ('faces with a person', 'ix_face_state', ('face_state',), _psycopg(repo._FACE_PEOPLE)),
    ('state of faces', 'pk_face_state', ('face_state',), _psycopg(repo._PEOPLE_OF_FACES)),
    ('reference faces', 'ix_entity_edges_subject', ('entity_edges', 'face_state'), _psycopg(repo._PROTOTYPES)),
    ('edges of faces', 'ix_entity_edges_subject', ('entity_edges',), _psycopg(repo._EDGES_OF_FACES)),
    ('edge deletes by face', 'ix_entity_edges_subject', ('entity_edges',), _psycopg(repo._DELETE_EDGES)),
    ('work list', 'ix_analysis_ledger_open', ('analysis_ledger',), _psycopg(repo._PENDING)),
    ('open rows of photos', 'ix_analysis_ledger_open', ('analysis_ledger',), _psycopg(repo._OPEN_OF_PHOTOS)),
    ('persons', 'ix_entity_state_list', ('entity_state',), _psycopg(repo._PERSONS)),
    ('any person', 'ix_entity_state_list', ('entity_state',), _psycopg(repo._ANY_PERSON)),
    ('persons under a forget', 'ix_erasure_jobs_project_id', ('erasure_jobs',), _psycopg(repo._UNDER_FORGET)),
    ('person counts', 'ix_face_state_person_entity_key', ('face_state', 'faces'), _psycopg(repo._PERSON_FACES)),
)  # fmt: skip


def _seed(conn: psycopg.Connection) -> dict[str, Any]:
    return people_handle(seed.seed_people(conn, app_role=APP_ROLE))


PG_SEED = Seed(_seed, defer_foreign_keys=PEOPLE_TABLES)


@pytest.fixture(scope='module')
def planner(pg):
    people = people_from_handle(seed_handle(pg, PG_SEED))
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        keep = people.face_keys[:500]
        yield (
            conn,
            {
                'p': people.project,
                'stream_project': people.project,
                'stream_keys': people.face_keys,
                'photos': people.photo_keys,
                'faces': people.face_keys,
                'names': list(repo.OWNED),
                'keep_face': keep,
                'keep_person': [people.person_keys[0]] * len(keep),
                'keep_analyser': [people.analysers['face_grouping']] * len(keep),
                'after': 0,
                'n': 1000,
                'cap': 1_000_001,
                'persons': people.person_keys,
                'states': list(repo.OWNING),
            },
            people.face_table,
        )


def explain(conn: Any, statement: str, params: dict[str, Any]) -> str:
    return '\n'.join(r[0] for r in app_explain(conn, 'EXPLAIN ' + statement, params).fetchall())


@pytest.mark.parametrize(('case', 'index', 'tables', 'statement'), CASES, ids=[c[0] for c in CASES])
def test_each_people_statement_uses_its_index_and_never_scans_its_table(
    planner, case: str, index: str, tables: tuple[str, ...], statement: str
) -> None:
    conn, params, _table = planner
    plan = explain(conn, statement, params)
    assert index in plan, f'{case}: {index} is not used:\n{plan}'
    for table in tables:
        assert f'Seq Scan on {table}' not in plan, f'{case}:\n{plan}'


def test_the_work_list_reads_the_pending_rows_and_never_the_done_ones(planner) -> None:
    conn, params, _table = planner
    rows = app_explain(
        conn, 'EXPLAIN (ANALYZE, FORMAT JSON) ' + _psycopg(repo._PENDING), params
    ).fetchone()[0]
    done = conn.execute("SELECT count(*) FROM analysis_ledger WHERE state = 'done'").fetchone()[0]
    assert done > 1_000_000

    top = rows[0]['Plan']
    assert int(top['Actual Rows']) == params['n']
    assert scanned(top) <= 2 * seed.LIBRARY_FACES // seed.PENDING_EVERY, top


def test_the_face_vectors_are_read_by_key_through_the_tables_primary_key(planner) -> None:
    conn, params, table = planner
    copy = vectors_by_keys_sql(table)
    statement = _psycopg(copy[len('COPY (') : copy.rindex(') TO STDOUT')])
    plan = explain(conn, statement, params)
    assert '_pkey' in plan, plan
    assert 'Seq Scan' not in plan, plan
