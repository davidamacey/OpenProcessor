"""The job reads and writes the dispatcher and the API send.

Each statement is captured from the function that sends it (``_site_plan.captured_sync``: the SQL the product
sends, not a copy) and explained as the application role (``_app_plan.app_explain``) against the library of
100,000 photos beside its neighbour and the tables ``_library_extras_seed`` fills.
"""

from __future__ import annotations

import datetime as dt

import pytest
from _site_plan import LIBRARY_SEED, app_engine, captured_sync, check, library

from src.db.repos import combine_runs, jobs


pytestmark = [pytest.mark.db]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'app_engine', 'library']


def _job(conn, project, status='queued'):
    return conn.execute(
        'SELECT id FROM jobs WHERE project_id = %s AND status = %s ORDER BY id LIMIT 1',
        (project, status),
    ).fetchone()[0]


def test_the_active_job_of_a_group_is_read_through_the_one_active_index(
    library, app_engine
) -> None:
    conn, project = library
    st = captured_sync(
        app_engine, lambda s: jobs.active_job_id(s, project, 'group', 'scope'), project
    )
    check(conn, st, project, never_scanned=('jobs',), count=1)


def test_the_active_values_of_a_param_read_the_active_jobs_of_a_kind(library, app_engine) -> None:
    conn, project = library
    st = captured_sync(app_engine, lambda s: jobs.active_param_values(s, 'a', 'key'), project)
    # the statement names a kind and the active statuses and no project: ``ix_jobs_active`` holds exactly those
    # rows by kind, where ``ix_jobs_project_recent`` leads with the project and would be read in full
    check(conn, st, project, never_scanned=('jobs',), indexes=('ix_jobs_active',), count=1)


def test_a_job_is_marked_dispatched_read_and_paused_by_its_primary_key(library, app_engine) -> None:
    conn, project = library
    job = _job(conn, project)
    for call in (
        lambda s: jobs.mark_dispatched(s, job),
        lambda s: jobs.read_head(s, job),
        lambda s: jobs.pause(s, job, 'user'),
    ):
        st = captured_sync(app_engine, call, project)
        check(conn, st, project, never_scanned=('jobs',), count=1)


def test_the_jobs_a_restore_drain_paused_are_found_among_the_open_ones(library, app_engine) -> None:
    conn, project = library
    since = dt.datetime.now(dt.UTC)
    st = captured_sync(app_engine, lambda s: jobs.requeue_drained(s, since), project)
    check(conn, st, project, never_scanned=('jobs',), count=1)


def test_the_live_copy_job_of_a_building_target_reads_no_job_history(library, app_engine) -> None:
    conn, project = library
    st = captured_sync(app_engine, lambda s: combine_runs.has_live_build_job(s, project), project)
    # the two live-status branches are the predicates of ``ix_jobs_active`` and ``ix_jobs_interrupted``
    check(conn, st, project, never_scanned=('jobs',), count=1)


def test_the_sweep_of_stopped_copy_jobs_reaches_each_job_by_its_run(library, app_engine) -> None:
    conn, project = library
    for after in (None, _job(conn, project)):
        st = captured_sync(
            app_engine, lambda s, a=after: combine_runs.stopped_copies(s, a, 100), project
        )
        check(conn, st, project, never_scanned=('jobs',), count=1)


def test_what_a_stopped_copy_began_is_dropped_by_the_jobs_primary_key(library, app_engine) -> None:
    conn, project = library
    job = _job(conn, project)
    st = captured_sync(app_engine, lambda s: jobs.drop_begun_copy(s, job), project)
    check(conn, st, project, never_scanned=('jobs',), count=1)
