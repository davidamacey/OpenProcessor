"""The retention and recovery statements of the periodic worker (deployment scope).

Each statement is captured from the function that sends it (``_site_plan.captured_sync``: the SQL the product
sends, not a copy) and explained as the application role (``_app_plan.app_explain``) against the library of
100,000 photos beside its neighbour and the tables ``_library_extras_seed`` fills.
"""

from __future__ import annotations

import datetime as dt

import pytest
from _site_plan import LIBRARY_SEED, app_engine, captured_sync, check, library

from src.db.repos import jobs_reaper


pytestmark = [pytest.mark.db]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'app_engine', 'library']


def test_the_tick_lock_takes_no_table(library, app_engine) -> None:
    _conn, _ = library
    st = captured_sync(app_engine, lambda s: jobs_reaper.try_tick_lock(s, 7001), None)
    assert len(st) == 1


def test_the_expired_leases_are_found_through_the_live_status_index(library, app_engine) -> None:
    conn, _ = library
    st = captured_sync(app_engine, lambda s: jobs_reaper.lose_expired(s), None)
    check(
        conn,
        st[:1],
        None,
        never_scanned=('jobs',),
        indexes=(
            'ix_jobs_live',
            'pk_jobs',
        ),
    )


def test_an_exhausted_or_requeued_job_is_written_by_its_primary_key(library, app_engine) -> None:
    conn, project = library
    job = conn.execute(
        'SELECT id FROM jobs WHERE project_id = %s ORDER BY id LIMIT 1', (project,)
    ).fetchone()[0]
    for call in (
        lambda s: jobs_reaper.fail_exhausted(s, job),
        lambda s: jobs_reaper.requeue(s, job, 'interrupted'),
    ):
        st = captured_sync(app_engine, call, None)
        check(conn, st[:1], None, never_scanned=('jobs',), count=None)


def test_the_retention_delete_takes_the_oldest_terminal_jobs_through_the_finished_index(
    library, app_engine
) -> None:
    conn, _ = library
    st = captured_sync(
        app_engine, lambda s: jobs_reaper.delete_old_terminal_jobs(s, dt.timedelta(days=30)), None
    )
    check(
        conn,
        st[-1:],
        None,
        never_scanned=('jobs',),
        indexes=(
            'ix_jobs_finished_at',
            'pk_jobs',
        ),
    )


def test_a_clear_of_failed_jobs_narrows_to_the_project_index(library, app_engine) -> None:
    conn, project = library
    st = captured_sync(
        app_engine,
        lambda s: jobs_reaper.delete_old_terminal_jobs(
            s, dt.timedelta(0), project_id=project, kinds=['a'], statuses=['failed']
        ),
        None,
    )
    check(
        conn,
        st[-1:],
        None,
        never_scanned=('jobs',),
        indexes=(
            'ix_jobs_project_recent',
            'pk_jobs',
        ),
    )


def test_the_small_registries_are_swept_by_their_age(library, app_engine) -> None:
    conn, _ = library
    for call in (
        lambda s: jobs_reaper.delete_stale_workers(s, dt.timedelta(days=1)),
        lambda s: jobs_reaper.delete_stale_gpu_devices(s, dt.timedelta(days=1)),
        lambda s: jobs_reaper.delete_expired_claims(s),
    ):
        st = captured_sync(app_engine, call, None)
        check(conn, st, None, count=1)
