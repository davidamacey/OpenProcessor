"""The chapter 2 gate scripts run end to end on a small project, as the gate runs them.

Every script of ``scripts/validation/ch2_*`` is its own process (the fold of a key range is a child process of
the seed and of the rebuild), and a process opens a scoped transaction only after it has bound an actor
(``op_bind_scope`` answers ``actor_not_set`` to none). The pure tests of ``test_ch2_gate_scripts.py`` never open
one, so a script that forgot to bind the system went unseen until the 1,000,000-row seed failed after half an
hour. These tests start each script on a database copy and read its exit code.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest


if TYPE_CHECKING:
    from collections.abc import Mapping

    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / 'scripts' / 'validation'
PROJECT = 'ch2-gate-small'
ROWS = 2500
"""More than one ``rebuild_states`` chunk (1,000 items), so the seed's refold starts child processes."""
TIMEOUT_S = 600


def _run(script: str, env: Mapping[str, str], *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # our own interpreter on a repo script; bounded
        [sys.executable, str(SCRIPTS / script), *args],
        env={**os.environ, 'PYTHONPATH': str(ROOT), **env},
        capture_output=True,
        text=True,
        timeout=TIMEOUT_S,
        check=False,
        cwd=ROOT,
    )


def _explain(done: subprocess.CompletedProcess[str]) -> str:
    return f'exit {done.returncode}\nstdout:\n{done.stdout[-2000:]}\nstderr:\n{done.stderr[-3000:]}'


@pytest.fixture(scope='module')
def seeded(pg_module_own: PgDatabase) -> Mapping[str, str]:
    """The environment of a database copy that the seed has filled: the seed's refold runs two child processes."""
    env = {**pg_module_own.environ(), 'CH2_REBUILD_PROCS': '2'}
    done = _run('ch2_seed_rows.py', env, str(ROWS), '--project', PROJECT, '--vector-dim', '8')
    assert done.returncode == 0, _explain(done)
    assert 'rebuild_states in 2 key ranges' in done.stderr, _explain(done)
    return env


def test_a_fold_child_acts_as_the_system(
    seeded: Mapping[str, str], pg_module_own: PgDatabase
) -> None:
    with pg_module_own.engine('super').connect() as conn:
        project = conn.exec_driver_sql(
            'SELECT id FROM projects WHERE slug = %s', (PROJECT,)
        ).scalar_one()
    done = _run('ch2_fold_ranges.py', seeded, '--fold-range', str(project), '0', '-', '[1/1]')
    assert done.returncode == 0, _explain(done)


def test_the_derived_rebuild_acts_as_the_system(seeded: Mapping[str, str]) -> None:
    done = _run('ch2_derived_rebuild.py', seeded, '--project', PROJECT, '--step', 'states')
    assert done.returncode == 0, _explain(done)


def test_the_two_process_load_acts_as_the_system(seeded: Mapping[str, str]) -> None:
    done = _run(
        'ch2_two_process_load.py',
        seeded,
        '--project',
        PROJECT,
        '--processes',
        '2',
        '--ops',
        '5',
        '--objects',
        '20',
    )
    assert done.returncode == 0, _explain(done)


def test_the_drawn_items_fold_without_a_detector_value(
    seeded: Mapping[str, str], pg_module_own: PgDatabase
) -> None:
    """One item in a hundred is a box a person drew: it folds to a state of its own, with no detector
    confidence or class name, which is the walk's missing segment the plan tests read at gate size."""
    with pg_module_own.engine('super').connect() as conn:
        items, states, missing = conn.exec_driver_sql(
            'SELECT (SELECT count(*) FROM items i JOIN projects p ON p.id = i.project_id '
            'WHERE p.slug = %(s)s), count(*), '
            'count(*) FILTER (WHERE s.detector_confidence IS NULL AND s.detector_class_name IS NULL '
            "AND s.geometry_source = 'human') "
            'FROM item_state s JOIN projects p ON p.id = s.project_id WHERE p.slug = %(s)s',
            {'s': PROJECT},
        ).one()
    assert states == items == ROWS
    assert missing == ROWS // 100
