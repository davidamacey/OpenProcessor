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
from _library9_frame import explain_sql, make_planner, seeded_registry


pytestmark = pytest.mark.db

SEEDED, seeded = seeded_registry()
planner = pytest.fixture(scope='module', name='planner')(make_planner(SEEDED))

TARGETS_PER_SET = 3
"""A person has a few targets: the local folder and one or two off-site places."""
RUNS_PER_TARGET = 3_000
"""A nightly backup, a verify and a prune for about three years, per target."""
VERIFY_EVERY = 7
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
    """Every target's history: one backup an hour apart, each seventh verified, the oldest forgotten."""
    conn.execute(
        'INSERT INTO backup_runs (run_id, target_key, kind, status, started_at, finished_at, db_snapshot, '
        'verified_at, forgotten_at) '
        "SELECT gen_random_uuid(), t.target_key, 'backup', 'succeeded', "
        "now() - g * interval '1 hour', now() - g * interval '1 hour' + interval '10 minutes', "
        "md5(t.name || '-' || g), "
        "CASE WHEN mod(g, %(verify)s) = 0 THEN now() - g * interval '1 hour' END, "
        'CASE WHEN g > %(forgotten)s THEN now() END '
        "FROM backup_targets t CROSS JOIN generate_series(1, %(n)s) g WHERE t.name LIKE 'seed-' || %(base)s || '-%%'",
        {'base': base, 'n': RUNS_PER_TARGET, 'verify': VERIFY_EVERY, 'forgotten': FORGOTTEN_BEYOND},
    )


T1_SQL = (
    'SELECT target_key, target_id, name, kind, repository, enabled, time_zone, schedule_hour, every_hours, '
    'keep_daily, keep_weekly, keep_monthly, include_originals, include_state_files, '
    'include_promoted_models, include_install_files, include_sources, verify_every_days, '
    'check_next_group, check_groups FROM backup_targets ORDER BY target_key'
)
"""T1, every target: the table holds a handful of rows (one page), so the read has no index to choose. The
lane that writes ``src/db/repos/backup_targets.py`` replaces this literal with its constant."""


def test_t1_every_target_is_read_as_the_application_role_from_the_one_table(planner) -> None:
    conn, _params = planner
    plan = explain_sql(conn, T1_SQL, {})
    assert 'on backup_targets' in plan, plan
    assert 'backup_runs' not in plan, plan
    rows = conn.execute('SELECT count(*) FROM backup_targets').fetchone()[0]
    assert rows == 2 * TARGETS_PER_SET
    estimate = int(re.search(r'rows=(\d+)', plan).group(1))  # type: ignore[union-attr]
    assert estimate <= 50, plan  # the planner knows the table is one page
