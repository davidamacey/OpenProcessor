"""Plans of the bake-off record's statements (pending the wave run: needs PostgreSQL 18).

``src/db/repos/bakeoff.py`` records where a run's results are by the run's job and reads the bake-offs still active.
The world is 30,000 jobs of each of two projects, almost all finished (3,000 of them bake-offs, each with its
``bakeoff_runs`` row, the rest ``noop``), analysed, the planner on its defaults.
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
from _plan_seed import analyse
from _research_seed import make_project
from _site_plan import assert_plan, plan_of_call
from fixtures.seed_cache import Seed, seed_handle

from src.db.repos import bakeoff


pytestmark = pytest.mark.db

JOBS = 30_000
RUNNING_EVERY = 2_000


def _world(conn: Any, project: uuid.UUID) -> None:
    conn.execute(
        'INSERT INTO jobs (id, project_id, kind, queue, status, max_queue_wait, requested_by, finished_at, owner, '
        'lease_expires_at) '
        "SELECT gen_random_uuid(), %s, CASE WHEN g <= 3000 THEN 'bakeoff' ELSE 'noop' END, 'jobs', "
        "CASE WHEN g %% %s = 0 THEN 'running' ELSE 'completed' END, "
        "interval '1 hour', 'test', CASE WHEN g %% %s <> 0 THEN now() END, CASE WHEN g %% %s = 0 THEN 'worker' END, "
        "CASE WHEN g %% %s = 0 THEN now() + interval '1 hour' END FROM generate_series(1, %s) g",
        (project, RUNNING_EVERY, RUNNING_EVERY, RUNNING_EVERY, RUNNING_EVERY, JOBS),
    )
    conn.execute(
        'INSERT INTO bakeoff_runs (job_id, project_id, eval_dataset_key, models) '
        "SELECT id, project_id, 'k', '[]' FROM jobs WHERE project_id = %s AND kind = 'bakeoff'",
        (project,),
    )


def _seed(conn: psycopg.Connection) -> dict[str, Any]:
    first = make_project(conn, f'bo-{uuid.uuid4().hex[:6]}')
    second = make_project(conn, f'bo-{uuid.uuid4().hex[:6]}')
    conn.execute('SET session_replication_role = replica')
    for project in (first, second):
        _world(conn, project)
    conn.execute('RESET session_replication_role')
    analyse(conn, 'jobs', 'bakeoff_runs')
    ((job,),) = conn.execute(
        'SELECT job_id FROM bakeoff_runs WHERE project_id = %s LIMIT 1', (first,)
    ).fetchall()
    return {'project': str(first), 'job': str(job)}


PG_SEED = Seed(_seed)


@pytest.fixture(scope='module')
def planner(pg):
    handle = seed_handle(pg, PG_SEED)
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        yield conn, uuid.UUID(handle['project']), uuid.UUID(handle['job'])


def test_the_results_key_of_a_run_is_set_by_its_job(planner) -> None:
    conn, project, job = planner
    plan = plan_of_call(
        conn, lambda s: bakeoff.set_results_key(s, job, 'slug', 'run'), project=project, sync=True
    )
    assert_plan(plan, ('pk_bakeoff_runs|bakeoff_runs_pkey',), never_scanned=('bakeoff_runs',))


def test_the_active_bakeoffs_are_found_by_the_index_of_the_active_jobs(planner) -> None:
    conn, _project, _job = planner
    plan = plan_of_call(conn, bakeoff.active_bakeoffs, project=None, sync=True)
    assert_plan(plan, ('ix_jobs_active',), never_scanned=('jobs',))
