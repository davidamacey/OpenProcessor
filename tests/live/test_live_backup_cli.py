"""`./openprocessor backup now|list|restore|recovery-sheet` against a live stack (``-m live``, stack-acting).

Replaces the test of the old ``db backup`` and ``db restore`` commands. The ownership of the vector and text tables
after a restore is checked where the restore is: ``tests/db/test_backup_dump_restore_db.py`` and, through the
stack's routes, ``test_live_restore.py``. This test drives the command line the way a person does, on the compose
project of the live harness (``VERIFY_COMPOSE_PROJECT``, ``conftest.COMPOSE_PROJECT``), and never names another
project. It lives directly in ``tests/live`` so the live conftest classifies it ``live_serial`` (it is in
``_classes.STACK_ACTING``: a backup holds the library's maintenance state and a restore swaps its database).

Known-unproven until pass 3: the command line builds its compose file list from the checkout it lives in
(``scripts/lib/compose_files.sh``) and refuses a project whose containers came from another folder
(``assert_project_owned`` in ``openprocessor``), so it reaches the harness only if the harness was started
from this checkout's own compose files. The harness (``docker/test/compose.yml``) was not, and these tests are
expected red there until pass 3 either starts the product stack for them or moves them to the install phase.
A red is a result for the pass-3 fix lane, never a reason to skip.

Run: ``.venv/bin/python -m pytest tests/live/test_live_backup_cli.py -m live``.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Final

import pytest

from tests.live.conftest import COMPOSE_PROJECT


pytestmark = pytest.mark.live

REPO_ROOT: Final = Path(__file__).resolve().parents[2]
RUN_S: Final = 3600.0


def _cli(*args: str, timeout: float = RUN_S) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, 'OP_PROJECT': COMPOSE_PROJECT}
    return subprocess.run(  # nosec B603  fixed argv, the checkout's own CLI
        [str(REPO_ROOT / 'openprocessor'), *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
        env=env,
    )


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
