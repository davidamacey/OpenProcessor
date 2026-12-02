"""`./openprocessor backup now|list|restore` against a live stack (``-m live``, pending the wave run).

Replaces the test of the old ``db backup`` and ``db restore`` commands. The ownership of the vector and text tables
after a restore is checked where the restore is: ``tests/db/test_backup_dump_restore_db.py``. This test drives the
command line the way a person does, on a stack the gate runbook starts under its own compose project
(``OP_BACKUP_LIVE_PROJECT`` names it; the test is skipped without it and never touches another project). It is not
under ``tests/db/``: every test there needs the ``db`` marker (``tests/fixtures/db_marker_policy.py``).

Run: ``OP_BACKUP_LIVE_PROJECT=<name> .venv/bin/python -m pytest tests/backup/test_backup_cli_live.py -m live``.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Final

import pytest


pytestmark = pytest.mark.live

REPO_ROOT: Final = Path(__file__).resolve().parents[2]
PROJECT: Final = os.environ.get('OP_BACKUP_LIVE_PROJECT', '')
RUN_S: Final = 3600.0


def _cli(*args: str, timeout: float = RUN_S) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, 'COMPOSE_PROJECT_NAME': PROJECT}
    return subprocess.run(  # nosec B603  fixed argv, the checkout's own CLI
        [str(REPO_ROOT / 'openprocessor'), *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
        env=env,
    )


@pytest.fixture(autouse=True)
def _project() -> None:
    if not PROJECT:
        pytest.skip('OP_BACKUP_LIVE_PROJECT names the live stack to drive')


def test_a_backup_made_from_the_command_line_is_listed_as_a_restore_point() -> None:
    before = _cli('backup', 'list', '--target', 'local')
    assert before.returncode == 0, before.stderr
    made = _cli('backup', 'now', '--target', 'local')
    assert made.returncode == 0, made.stderr + made.stdout
    after = _cli('backup', 'list', '--target', 'local')
    assert after.returncode == 0, after.stderr

    def ids(text: str) -> set[str]:
        return {
            ln.split()[0] for ln in text.splitlines() if ln.startswith('  ') and len(ln.split()) > 3
        }

    assert len(ids(after.stdout)) > len(ids(before.stdout))


def test_the_offline_restore_is_refused_while_the_api_answers() -> None:
    done = _cli('backup', 'restore', 'latest', '--offline', '--yes', timeout=120)
    assert done.returncode == 2
    assert 'answering' in done.stderr + done.stdout


def test_the_recovery_sheet_names_the_default_place_and_no_secret() -> None:
    done = _cli('backup', 'recovery-sheet', timeout=300)
    assert done.returncode == 0, done.stderr
    assert 'secrets/backup/local/repository_password' in done.stdout
    password = (REPO_ROOT / 'secrets' / 'backup' / 'local' / 'repository_password').read_text()
    assert password not in done.stdout
