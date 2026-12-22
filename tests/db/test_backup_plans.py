"""Plans of chapter 11's backup statements (pending the wave run: needs PostgreSQL 18).

The frame of the chapter: the ``planner`` fixture (``_library9_frame``) seeds this module's own ``@seeded``
loaders for ``backup_targets`` and ``backup_runs``, a library's worth of history for each target, and analyses
them. Both tables are deployment-wide, so the loaders ignore the project; the frame's two calls (a project and
its neighbour) therefore seed two sets of targets, which is what a second install of the same shape would add.
Every plan runs as the application role (``_app_plan.app_explain``). A lane that adds a statement over these
tables appends one loader or one test function here, never a second frame: L-BK appends R1, R2 and R4, L-VF
R3, L-SC and L-RS theirs.
"""

from __future__ import annotations

import re
import uuid
from typing import Any

import pytest
from _library9_frame import named, planner_frame, seed_planner, seeded_registry
from _site_plan import explain_sql
from fixtures.seed_cache import Seed

from src.db.repos import backup_run_rows, backup_runs as runs_repo, backup_targets as targets_repo


pytestmark = pytest.mark.db

SEEDED, seeded = seeded_registry()

TARGETS_PER_SET = 3
"""A person has a few targets: the local folder and one or two off-site places."""
RUNS_PER_TARGET = 3_000
"""A nightly backup, a verify and a prune for about three years, per target."""
VERIFY_EVERY = 7
PARTIAL_EVERY = 11
"""A partial run is a restore point: the points index holds it and the points statements read it."""
FORGOTTEN_BEYOND = 400
"""Retention keeps about a year of points: the runs older than this many are marked forgotten."""


@seeded('backup_targets')
def _targets(conn: Any, _project: uuid.UUID, base: int) -> None:
    conn.execute(
        'INSERT INTO backup_targets (name, kind, repository) '
        "SELECT 'seed-' || %(base)s || '-' || g, 'local', '/backup/local/repository-' || g "
        'FROM generate_series(1, %(n)s) g',
        {'base': base, 'n': TARGETS_PER_SET},
    )


@seeded('backup_runs')
def _runs(conn: Any, _project: uuid.UUID, base: int) -> None:
    """Every target's history: one backup an hour apart, each seventh verified, each eleventh partial, the oldest forgotten."""
    conn.execute(
        'INSERT INTO backup_runs (run_id, target_key, kind, status, started_at, finished_at, db_snapshot, '
        'verified_at, forgotten_at) '
        "SELECT gen_random_uuid(), t.target_key, 'backup', "
        "CASE WHEN mod(g, %(partial)s) = 0 THEN 'partial' ELSE 'succeeded' END, "
        "now() - g * interval '1 hour', now() - g * interval '1 hour' + interval '10 minutes', "
        "md5(t.name || '-' || g), "
        "CASE WHEN mod(g, %(verify)s) = 0 THEN now() - g * interval '1 hour' END, "
        'CASE WHEN g > %(forgotten)s THEN now() END '
        "FROM backup_targets t CROSS JOIN generate_series(1, %(n)s) g WHERE t.name LIKE 'seed-' || %(base)s || '-%%'",
        {
            'base': base,
            'n': RUNS_PER_TARGET,
            'verify': VERIFY_EVERY,
            'partial': PARTIAL_EVERY,
            'forgotten': FORGOTTEN_BEYOND,
        },
    )


def test_t1_every_target_is_read_as_the_application_role_from_the_one_table(planner) -> None:
    conn, _params = planner
    plan = explain_sql(conn, targets_repo.T1_SQL, {})
    assert 'on backup_targets' in plan, plan
    assert 'backup_runs' not in plan, plan
    rows = conn.execute('SELECT count(*) FROM backup_targets').fetchone()[0]
    assert rows == 2 * TARGETS_PER_SET
    match = re.search(r'rows=(\d+)', plan)
    assert match is not None, plan
    estimate = int(match.group(1))
    assert estimate <= 50, plan  # the planner knows the table is one page


def test_t2_one_target_by_its_wire_id_uses_the_unique_index(planner) -> None:
    conn, _params = planner
    plan = explain_sql(conn, targets_repo.T2_SQL, {'target_id': uuid.uuid4()})
    assert 'uq_backup_targets_target_id' in plan or 'Seq Scan on backup_targets' in plan, plan
    assert 'backup_runs' not in plan, plan


def test_r5_the_newest_backup_run_of_each_target_uses_the_target_index(planner) -> None:
    conn, _params = planner
    plan = explain_sql(conn, runs_repo.R5_LAST_RUN_SQL, {})
    assert 'ix_backup_runs_target' in plan, plan
    assert 'Seq Scan on backup_runs' not in plan, plan


def test_r6_the_newest_restore_point_of_each_target_uses_the_points_index(planner) -> None:
    conn, _params = planner
    plan = explain_sql(conn, runs_repo.R6_LAST_SUCCESS_SQL, {})
    assert 'ix_backup_runs_points' in plan, plan
    assert 'Seq Scan on backup_runs' not in plan, plan


def test_r7_the_newest_verified_run_of_each_target_uses_the_verified_index(planner) -> None:
    conn, _params = planner
    plan = explain_sql(conn, runs_repo.R7_LAST_VERIFIED_SQL, {})
    assert 'ix_backup_runs_verified' in plan, plan
    assert 'Seq Scan on backup_runs' not in plan, plan


def test_r14_the_last_good_backup_reads_the_target_index_backwards(planner) -> None:
    conn, _params = planner
    plan = explain_sql(conn, runs_repo.R14_LAST_GOOD_SQL, {})
    assert 'ix_backup_runs_target' in plan, plan
    assert 'Seq Scan on backup_runs' not in plan, plan


def test_r8_the_newest_restore_step_reads_the_target_index_not_the_heap(planner) -> None:
    conn, _params = planner
    plan = explain_sql(conn, runs_repo.R8_KEPT_SQL, {})
    assert 'Seq Scan on backup_runs' not in plan, plan
    assert 'backup_runs' in plan, plan


def test_r9_the_last_good_runs_bytes_read_the_target_index_backwards(planner) -> None:
    conn, _params = planner
    plan = explain_sql(conn, runs_repo.R9_LAST_BYTES_SQL.text, {'target_key': 1})
    assert 'ix_backup_runs_target' in plan or 'backup_runs_pkey' in plan, plan
    assert 'Seq Scan on backup_runs' not in plan, plan


def _first_target_key(conn) -> int:
    return int(conn.execute('SELECT min(target_key) FROM backup_targets').fetchone()[0])


def test_r1_a_targets_runs_page_walks_the_target_index_newest_first(planner) -> None:
    conn, _params = planner
    params = {'target_key': _first_target_key(conn), 'after': runs_repo.FIRST_AFTER, 'limit': 21}
    plan = explain_sql(conn, runs_repo.R1_RUNS_SQL, params)
    assert 'ix_backup_runs_target' in plan, plan
    assert 'Seq Scan on backup_runs' not in plan, plan
    assert 'Sort' not in plan, plan  # the index order is the page order


def test_r2_a_targets_restore_points_page_walks_the_points_index_newest_first(planner) -> None:
    conn, _params = planner
    params = {'target_key': _first_target_key(conn), 'after': runs_repo.FIRST_AFTER, 'limit': 21}
    plan = explain_sql(conn, runs_repo.R2_POINTS_SQL, params)
    assert 'ix_backup_runs_points' in plan, plan
    assert 'Seq Scan on backup_runs' not in plan, plan
    assert 'Sort' not in plan, plan


def test_the_seed_holds_partial_runs_the_points_statements_must_count(planner) -> None:
    conn, _params = planner
    partial = conn.execute(
        "SELECT count(*) FROM backup_runs WHERE status = 'partial' AND forgotten_at IS NULL"
    ).fetchone()[0]
    assert partial > 0
    params = {'target_key': _first_target_key(conn), 'cap': 10_001}
    counted = conn.execute(
        "SELECT count(*) FROM backup_runs WHERE target_key = %(target_key)s AND kind = 'backup' "
        "AND status IN ('succeeded', 'partial') AND forgotten_at IS NULL",
        params,
    ).fetchone()[0]
    assert counted == FORGOTTEN_BEYOND


def test_the_capped_counts_stop_at_the_cap_through_the_same_indexes(planner) -> None:
    conn, _params = planner
    params = {'target_key': _first_target_key(conn), 'cap': 10_001}
    runs_plan = explain_sql(conn, runs_repo.R1_COUNT_SQL, params)
    points_plan = explain_sql(conn, runs_repo.R2_COUNT_SQL, params)
    assert 'ix_backup_runs_target' in runs_plan, runs_plan
    assert 'ix_backup_runs_points' in points_plan, points_plan
    assert 'Seq Scan on backup_runs' not in runs_plan + points_plan


def test_r10_the_last_restore_reads_the_target_index_not_the_heap(planner) -> None:
    conn, _params = planner
    plan = explain_sql(conn, runs_repo.R10_LAST_RESTORE_SQL, {})
    assert 'Seq Scan on backup_runs' not in plan, plan


def test_r11_the_row_estimates_come_from_the_catalogue_not_a_count(planner) -> None:
    conn, _params = planner
    plan = explain_sql(conn, runs_repo.R11_ESTIMATES_SQL.text, {})
    assert 'pg_class' in plan, plan
    assert 'Aggregate' not in plan, plan


def test_r4_the_reconcile_upsert_is_one_insert_that_skips_what_exists(planner) -> None:
    conn, _params = planner
    plan = explain_sql(
        conn,
        runs_repo.R4_INSERT_POINTS_SQL.text,
        {'target_key': _first_target_key(conn), 'points': '[]'},
    )
    assert 'Insert on backup_runs' in plan, plan
    assert 'ON CONFLICT' in plan.upper() or 'Conflict' in plan, plan


def test_r4_adopting_a_running_row_finds_it_by_its_run_id_not_by_a_scan(planner) -> None:
    conn, _params = planner
    plan = explain_sql(
        conn,
        runs_repo.R4_ADOPT_POINTS_SQL.text,
        {'target_key': _first_target_key(conn), 'points': '[]'},
    )
    assert 'Update on backup_runs' in plan, plan
    assert 'Seq Scan on backup_runs' not in plan, plan


def test_r13_marking_forgotten_runs_walks_one_targets_rows_through_the_target_index(
    planner,
) -> None:
    conn, _params = planner
    plan = explain_sql(
        conn,
        named(runs_repo.R13_MARK_FORGOTTEN_SQL),  # the bind is an array: it keeps its type
        {'target_key': _first_target_key(conn), 'present': ['deadbeef']},
    )
    assert 'ix_backup_runs' in plan, plan
    assert 'Seq Scan on backup_runs' not in plan, plan


def test_r14_the_newest_unchecked_backup_of_each_target_uses_the_restore_points_index(
    planner,
) -> None:
    """The statement asks for the newest finished, not forgotten backup of a target: the predicate of the
    partial index ``ix_backup_runs_points`` (R2), which is smaller than the target index and ordered by run."""
    conn, _params = planner
    plan = explain_sql(conn, runs_repo.R14_PENDING_VERIFY_SQL, {})
    assert 'ix_backup_runs_points' in plan, plan
    assert 'Seq Scan on backup_runs' not in plan, plan


def test_r15_the_newest_prune_of_each_target_uses_the_target_index(planner) -> None:
    conn, _params = planner
    plan = explain_sql(conn, runs_repo.R15_LAST_PRUNE_SQL, {})
    assert 'ix_backup_runs_target' in plan, plan
    assert 'Seq Scan on backup_runs' not in plan, plan


def test_r16_how_a_targets_runs_ended_is_read_through_the_target_index(planner) -> None:
    conn, _params = planner
    plan = explain_sql(
        conn, backup_run_rows.R16_RUN_ROWS_SQL.text, {'target_key': _first_target_key(conn)}
    )
    assert 'ix_backup_runs_target' in plan, plan
    assert 'Seq Scan on backup_runs' not in plan, plan


def test_the_stale_prune_rows_are_found_through_the_target_index(planner) -> None:
    conn, _params = planner
    plan = explain_sql(
        conn, runs_repo.FAIL_STALE_PRUNE_SQL.text, {'target_key': _first_target_key(conn)}
    )
    assert 'ix_backup_runs' in plan, plan
    assert 'Seq Scan on backup_runs' not in plan, plan


# --- a verify's statements; R3, the last verified run, is R7 above ---------------------------------


def _first_run_id(conn) -> str:
    return str(
        conn.execute('SELECT run_id FROM backup_runs ORDER BY run_key LIMIT 1').fetchone()[0]
    )


def _uses_unique_run_id(plan: str) -> bool:
    return 'uq_backup_runs_run_id' in plan or 'backup_runs_pkey' in plan


def test_one_run_by_its_wire_id_uses_the_unique_index(planner) -> None:
    conn, _params = planner
    params = {'run_id': _first_run_id(conn), 'target_key': _first_target_key(conn)}
    plan = explain_sql(conn, runs_repo.RUN_BY_ID_SQL.text, params)
    assert _uses_unique_run_id(plan), plan
    assert 'Seq Scan on backup_runs' not in plan, plan


def test_a_verifys_writes_find_their_row_by_the_unique_run_id(planner) -> None:
    conn, _params = planner
    run_id = _first_run_id(conn)
    shape = {'verify': '{}', 'run_id': run_id}
    for statement, extra in (
        (runs_repo.FINISH_VERIFY_SQL, {'status': 'failed', 'error_code': None}),
        (runs_repo.RECORD_RESTORE_SQL, {'passed': True}),
        (runs_repo.RECORD_CHECK_SQL, {}),
    ):
        plan = explain_sql(conn, statement.text, {**shape, **extra})
        assert _uses_unique_run_id(plan), plan
        assert 'Seq Scan on backup_runs' not in plan, plan


def test_the_verify_row_is_one_insert(planner) -> None:
    conn, _params = planner
    params = {'run_id': str(uuid.uuid4()), 'target_key': _first_target_key(conn), 'job_id': None}
    plan = explain_sql(conn, runs_repo.INSERT_VERIFY_SQL.text, params)
    assert 'Insert on backup_runs' in plan, plan


def test_stale_verify_rows_are_found_through_the_target_index(planner) -> None:
    conn, _params = planner
    plan = explain_sql(
        conn, runs_repo.FAIL_STALE_VERIFY_SQL.text, {'target_key': _first_target_key(conn)}
    )
    assert 'ix_backup_runs' in plan, plan
    assert 'Seq Scan on backup_runs' not in plan, plan


def test_the_next_check_group_is_one_update_by_the_targets_key(planner) -> None:
    conn, _params = planner
    plan = explain_sql(
        conn,
        # the statement's modulo is not a placeholder
        runs_repo.ADVANCE_GROUP_SQL.text.replace('%', '%%'),
        {'target_key': _first_target_key(conn)},
    )
    assert 'Update on backup_targets' in plan, plan
    assert 'backup_targets_pkey' in plan or 'Seq Scan on backup_targets' in plan, (
        plan
    )  # one-page table
    assert 'backup_runs' not in plan, plan


# --- lane L-RS: the work the restore stops before its swap ------------------------------------------------

LIVE_JOBS = 40_000
"""A busy server's history: a few jobs still running among tens of thousands done."""


@seeded('jobs')
def _jobs(conn: Any, project: uuid.UUID, base: int) -> None:
    """Done jobs of two queues, one in 5,000 still running (a backup among them, which the restore keeps)."""
    conn.execute(
        'INSERT INTO jobs (project_id, kind, queue, status, max_queue_wait, requested_by, owner, '
        'lease_expires_at, exclusive_group, finished_at, created_at) '
        "SELECT %(p)s, 'library_places', 'library', "
        "CASE WHEN mod(g, 5000) = 0 THEN 'running' ELSE 'completed' END, interval '1 hour', 'api', "
        "CASE WHEN mod(g, 5000) = 0 THEN 'worker' END, "
        "CASE WHEN mod(g, 5000) = 0 THEN now() + interval '1 minute' END, "
        # one running backup: ``uq_jobs_one_active`` holds one active job per exclusive group
        "CASE WHEN g = 20000 THEN 'backup' END, "
        "CASE WHEN mod(g, 5000) <> 0 THEN now() - g * interval '1 minute' END, "
        "now() - g * interval '1 minute' FROM generate_series(1, %(n)s) g",
        {'p': project, 'n': LIVE_JOBS},
    )


def test_rs1_the_running_work_outside_the_backup_group_reads_the_live_index(planner) -> None:
    conn, _params = planner
    plan = explain_sql(conn, runs_repo.RS1_LIVE_WORK_SQL.text, {'cap': runs_repo.LIVE_WORK_CAP})
    assert 'ix_jobs_live' in plan, plan
    assert 'Seq Scan on jobs' not in plan, plan


def test_rs2_a_restores_later_detail_finds_its_row_by_the_unique_run_id(planner) -> None:
    conn, _params = planner
    plan = explain_sql(
        conn,
        runs_repo.ADD_RESTORE_DETAIL_SQL.text,
        {'run_id': _first_run_id(conn), 'detail': '{}'},
    )
    assert _uses_unique_run_id(plan), plan
    assert 'Seq Scan on backup_runs' not in plan, plan


def test_rs3_a_restore_step_recorded_in_the_live_database_is_one_insert(planner) -> None:
    conn, _params = planner
    target_id = conn.execute('SELECT target_id FROM backup_targets LIMIT 1').fetchone()[0]
    params = {
        'run_id': str(uuid.uuid4()),
        'target_id': str(target_id),
        'kind': 'restore_discard',
        'status': 'succeeded',
        'started_at': '2026-12-01T00:00:00+00:00',
        'error_code': None,
    }
    plan = explain_sql(conn, runs_repo.INSERT_RESTORE_DONE_SQL.text, params)
    assert 'Insert on backup_runs' in plan, plan
    assert 'Seq Scan on backup_runs' not in plan, plan


def test_t4_a_target_is_removed_by_its_name_through_the_unique_index(planner) -> None:
    conn, _params = planner
    plan = explain_sql(conn, targets_repo.DELETE_SQL, {'name': 'seed-none'})
    assert 'uq_backup_targets_name' in plan or 'Seq Scan on backup_targets' in plan, plan
    assert 'backup_runs' not in plan, plan


def _seed(conn: Any) -> dict[str, str]:
    return seed_planner(conn, SEEDED)


PG_MODULE_OWN_SEED = Seed(_seed)


@pytest.fixture(scope='module')
def planner(pg_module_own: Any) -> Any:
    yield from planner_frame(pg_module_own, PG_MODULE_OWN_SEED)
