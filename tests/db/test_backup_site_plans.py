"""Plans of the backup repositories' own statements (pending the wave run: needs PostgreSQL 18).

On the frame of ``test_backup_plans`` (three targets of each of two installs, 3,000 runs each): the statements of
``backup_runs`` and ``backup_targets`` are the repositories' own constants, and the functions run against a recording
session so the statement planned is the one they send. A statement that only changes the database (``ALTER
DATABASE``, ``DROP DATABASE``, ``TRUNCATE``, ``GRANT``) has no plan and is named in the module docstring of its
repository instead; the catalogue reads and the advisory-lock calls plan as a result node.
"""

from __future__ import annotations

import uuid
from contextlib import nullcontext
from typing import Any

import pytest
import test_backup_plans as world
from _site_plan import assert_plan, explain, plan_of, plan_of_call, queued_backlog
from psycopg.types.json import Jsonb

from src.db.repos import backup_databases, backup_runs as runs, backup_targets as targets


pytestmark = pytest.mark.db

PG_MODULE_OWN_SEED = world.PG_MODULE_OWN_SEED
planner = world.planner
RUN = uuid.uuid4()
RUNS = 'backup_runs'
TARGET = {'target_key': 1}
LOCK = {'class': 7, 'key': 'op'}
DETAIL = Jsonb({'files': 1})
FINISH = {
    'status': 'succeeded', 'error_code': None, 'db_snapshot': 's', 'files_snapshots': ['a'],
    'schema_revision': '1', 'manifest': Jsonb({}), 'bytes_added': 1, 'run_id': RUN,
}  # fmt: skip
PAGE = {**TARGET, 'after': runs.FIRST_AFTER, 'limit': 21}

TARGETS_ONLY = frozenset(
    {'insert restore running', 'new target', 'sources of targets', 'delete a target by name'}
)
"""The cases on ``backup_targets``, a table of one page whatever the install holds: a planner left to itself reads
it with a sequential scan, so the plan is read with those off, which shows the key the statement has to use."""


# (case, statement, values, indexes (a|b: either) the plan reads, tables it never reads in full)
STATEMENTS: tuple[tuple[str, Any, dict[str, Any], tuple[str, ...], tuple[str, ...]], ...] = (
    ('insert running', runs.INSERT_RUNNING_SQL, {'run_id': RUN, **TARGET, 'job_id': None}, (), ()),
    ('fail stale', runs.FAIL_STALE_SQL, TARGET, ('ix_backup_runs_target',), (RUNS,)),
    ('finish', runs.FINISH_SQL, FINISH, ('uq_backup_runs_run_id',), (RUNS,)),
    (
        'insert prune running',
        runs.INSERT_PRUNE_RUNNING_SQL,
        {'run_id': RUN, **TARGET, 'job_id': None},
        (),
        (),
    ),
    ('point', runs.POINT_SQL, {'run_id': RUN, **TARGET}, ('uq_backup_runs_run_id',), (RUNS,)),
    (
        'finish restore',
        runs.FINISH_RESTORE_SQL,
        {'run_id': RUN, 'detail': DETAIL},
        ('uq_backup_runs_run_id',),
        (RUNS,),
    ),
    (
        'insert restore running',
        runs.INSERT_RESTORE_RUNNING_SQL,
        {
            'run_id': RUN,
            'target_id': RUN,
            'kind': 'restore',
            'started_at': None,
            'error_code': None,
            'detail': DETAIL,
        },
        ('uq_backup_targets_target_id',),
        (),
    ),
    (
        'copy targets',
        runs.COPY_TARGETS_SQL,
        {'rows': Jsonb([])},
        (),
        (),
    ),
    ('live databases', runs.DATABASES_SQL, {'names': ['op']}, (), ()),
    ('other sessions', runs.OTHER_SESSIONS_SQL, {'name': 'op'}, (), ()),
    ('terminate', runs.TERMINATE_SQL, {'name': 'op', 'timeout_ms': 100}, (), ()),
    ('size of a database', runs.DATABASE_SIZE_SQL, {'name': 'op'}, (), ()),
    ('take the session lock', runs.TRY_SESSION_LOCK_SQL, LOCK, (), ()),
    ('free the session lock', runs.SESSION_UNLOCK_SQL, LOCK, (), ()),
    ('export the snapshot', runs.EXPORT_SNAPSHOT_SQL, {}, (), ()),
    ('manifest meta', runs.META_SQL, {}, (), ()),
    ('row counts of every table', runs.ROW_COUNTS_SQL, {}, (), ()),
    ('ping', runs.PING_SQL, {}, (), ()),
    ('settled xid', runs.SETTLED_XID_SQL, {}, (), ()),
    ('expire leases', runs.EXPIRE_LEASES_SQL, {}, ('ix_jobs_live',), ()),
    # once per restore, over every target's history: no index of its own
    ('the dumps own run', runs.DELETE_DUMPING_RUNS_SQL, {}, (), ()),
    (
        'sample originals',
        backup_databases.SAMPLE_ORIGINALS_SQL,
        {'salt': 's', 'n': 10},
        ('ix_photos_storage_key_c',),
        (),
    ),
    (
        'originals after a key',
        backup_databases.ORIGINALS_AFTER_SQL,
        {'after': 'store/projects/1/originals/a', 'n': 100},
        ('ix_photos_storage_key_c',),
        (),
    ),
    ('originals per project', runs.ORIGINALS_SQL, {}, ('ix_photos_storage_key_c',), ()),
    (
        'new target',
        targets.INSERT_SQL,
        {'name': 'x', 'kind': 'local', 'repository': '/r'},
        (),
        (),
    ),
    ('sources of targets', targets.SOURCES_SQL, {'ids': [RUN]}, (), ()),
    ('delete a target by name', targets.DELETE_SQL, {'name': 'x'}, ('uq_backup_targets_name',), ()),
)


BESIDE_A_BACKLOG = frozenset({'expire leases'})


@pytest.mark.parametrize(
    ('case', 'statement', 'values', 'uses', 'never'),
    STATEMENTS,
    ids=[s[0] for s in STATEMENTS],
)
def test_a_backup_statement_reads_its_index(planner, case, statement, values, uses, never) -> None:
    conn, params = planner
    # the restored jobs that say they run are read beside a busy queue (see ``queued_backlog``)
    backlog = queued_backlog(conn, params['p']) if case in BESIDE_A_BACKLOG else nullcontext()
    with backlog:
        plan = plan_of(conn, statement, values, small=case in TARGETS_ONLY)
    assert_plan(plan, uses, never_scanned=never)


def test_the_settles_after_a_restore_read_each_table_once(planner) -> None:
    """A job after a restore, once per restore: the rows at or above the settled xid are not keyed by project, so
    each statement reads its table in one pass (an UPDATE of ``photos`` and one of ``claims``, no sub-plan)."""
    conn, _ = planner
    for statement in (runs.SETTLE_PHOTOS_SQL, runs.SETTLE_CLAIMS_SQL):
        plan = plan_of(conn, statement, {'settled': '100'})
        assert 'SubPlan' not in plan, plan
        assert plan.count('Scan on') == 1, plan


def test_the_catalogue_reads_of_a_database_are_by_name(planner) -> None:
    conn, _ = planner
    for statement in (
        backup_databases.READ_SPEC_SQL,
        backup_databases.LIST_DATABASES_SQL,
        runs.DATABASE_GRANTS_SQL,
        runs.DATABASE_ROLE_SETTINGS_SQL,
    ):
        assert explain(conn, statement, ('op',))


TARGETS_FUNCTIONS = frozenset(
    {'a target by id', 'a new target', 'a target deleted', 'a target patched'}
)
FUNCTIONS = (
    ('runs page', lambda s: runs.runs_page(s, 1, runs.FIRST_AFTER, 21), ('ix_backup_runs_target',)),
    (
        'points page',
        lambda s: runs.points_page(s, 1, runs.FIRST_AFTER, 21),
        ('ix_backup_runs_points',),
    ),
    ('count runs', lambda s: runs.count_runs(s, 1, 100, points=False), ('ix_backup_runs_target',)),
    ('count points', lambda s: runs.count_runs(s, 1, 100, points=True), ('ix_backup_runs_points',)),
    ('last restore', lambda s: runs.last_restore(s), ()),
    ('newest restore step', lambda s: runs.newest_restore_step(s), ()),
    ('every target', lambda s: targets.list_all(s), ()),
    ('a target by id', lambda s: targets.get_by_id(s, RUN), ('uq_backup_targets_target_id',)),
    ('a new target', lambda s: targets.insert(s, 'x', 'local', '/r'), ()),
    ('a target deleted', lambda s: targets.delete_by_name(s, 'x'), ('uq_backup_targets_name',)),
    (
        'a target patched',
        lambda s: targets.patch(s, 1, {'enabled': True}),
        ('backup_targets_pkey|pk_backup_targets',),
    ),
)


@pytest.mark.parametrize(('case', 'call', 'uses'), FUNCTIONS, ids=[f[0] for f in FUNCTIONS])
def test_a_backup_function_sends_a_statement_that_reads_its_index(
    planner, case, call, uses
) -> None:
    conn, _ = planner
    plan = plan_of_call(conn, call, small=case in TARGETS_FUNCTIONS, tolerate=True)
    assert_plan(plan, uses, never_scanned=(RUNS,))
