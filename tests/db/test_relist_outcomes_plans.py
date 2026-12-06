"""Plan of the back-off read of the index beat, ``reindex_runs.relist_outcomes``.

The statement is the one the service sends (``relist_outcomes_statement``), with its bound values written in.
Run as the application role bound to a project, over 40 spaces of 1,500 runs each (60,000 runs and as many jobs)
beside a neighbour of the same size, asking for the 12 spaces of one tick: the runs are found by the
partial ``(space_id, id DESC) WHERE mode = 'relist'`` index and each run's job by its key, and neither table is read by a sequential scan. Nothing sets a
planner option: the rows are written one statement per table and the tables are analysed.
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import as_app
from _plan_seed import analyse
from _research_seed import ensure_model_version, make_project, make_space
from sqlalchemy.dialects import postgresql

from src.services.embedding_spaces.reindex_runs import relist_outcomes_statement


pytestmark = pytest.mark.db

SPACES = 40
RUNS_PER_SPACE = 1_500
ASKED = 12
PER_SPACE = 8


def _seed(conn: Any, project: uuid.UUID, model: uuid.UUID) -> list[uuid.UUID]:
    spaces = [
        make_space(conn, project, model, f's{n:03d}', target='frame', role='optional')
        for n in range(SPACES)
    ]
    conn.execute(
        'INSERT INTO jobs (project_id, kind, queue, status, max_queue_wait, requested_by, finished_at) '
        "SELECT %(p)s, 'embedding_reindex', 'jobs', CASE WHEN g %% 3 = 0 THEN 'failed' ELSE 'completed' END, "
        "interval '1 hour', 'test', now() - g * interval '1 minute' FROM generate_series(1, %(n)s) g",
        {'p': project, 'n': SPACES * RUNS_PER_SPACE},
    )
    conn.execute(
        'WITH j AS (SELECT id, row_number() OVER (ORDER BY id) AS n FROM jobs '
        "WHERE project_id = %(p)s AND kind = 'embedding_reindex'), "
        's AS (SELECT id, row_number() OVER (ORDER BY id) AS k FROM embedding_spaces WHERE project_id = %(p)s) '
        'INSERT INTO embedding_reindex_runs (project_id, space_id, job_id, mode, started_at, finished_at) '
        "SELECT %(p)s, s.id, j.id, CASE WHEN (j.n / %(s)s) %% 2 = 0 THEN 'relist' ELSE 'backfill' END, now(), now() "
        'FROM j JOIN s ON s.k = 1 + j.n %% %(s)s',
        {'p': project, 's': SPACES},
    )
    return spaces


@pytest.fixture(scope='module')
def planner(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        model = ensure_model_version(conn)
        project = make_project(conn, f'rl-{uuid.uuid4().hex[:8]}')
        other = make_project(conn, f'rl-{uuid.uuid4().hex[:8]}')
        spaces = _seed(conn, project, model)
        _seed(conn, other, model)
        analyse(conn, 'jobs', 'embedding_spaces', 'embedding_reindex_runs')
        yield conn, project, spaces[:ASKED]


def _statement(spaces: list[uuid.UUID]) -> str:
    return str(
        relist_outcomes_statement(spaces, PER_SPACE).compile(
            dialect=postgresql.dialect(), compile_kwargs={'literal_binds': True}
        )
    )


def test_the_outcomes_of_a_tick_are_read_by_the_space_index_and_the_job_key(planner) -> None:
    conn, project, spaces = planner
    with as_app(conn, project) as app:
        rows = app.execute('EXPLAIN (ANALYZE, TIMING OFF) ' + _statement(spaces)).fetchall()
    found = '\n'.join(r[0] for r in rows)
    assert 'Seq Scan on embedding_reindex_runs' not in found, found
    assert 'Seq Scan on jobs' not in found, found
    assert 'ix_embedding_reindex_runs_relist' in found, found
    assert 'pk_embedding_reindex_runs' not in found, found


def test_the_outcomes_are_the_newest_relist_runs_of_each_asked_space(planner) -> None:
    conn, project, spaces = planner
    with as_app(conn, project) as app:
        rows = app.execute(_statement(spaces)).fetchall()
    assert {r[0] for r in rows} == set(spaces)
    assert len(rows) == ASKED * PER_SPACE
