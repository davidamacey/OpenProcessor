"""`./openprocessor backup now|list|restore|recovery-sheet` of a real install (``-m install_cli``).

Replaces the test of the old ``db backup`` and ``db restore`` commands. The ownership of the vector and text tables
after a restore is checked where the restore is: ``tests/db/test_backup_dump_restore_db.py`` and, through the
stack's routes, ``tests/live/test_live_restore.py``. This test drives the command line the way a person does, from
the folder of an install: the command line builds its compose files from the folder it lives in and refuses a
project whose containers came from another folder (``assert_project_owned`` in ``openprocessor``), so it cannot
reach the docker test harness. ``OP_TEST_INSTALL_DIR`` names the install (tier py-install-cli, which the round runs
last: a backup holds the library's maintenance state and a restore swaps its database); the install's own ``.env``
names its compose project.

Run: ``OP_TEST_INSTALL_DIR=<dir> .venv/bin/python -m pytest tests/install -m install_cli``.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Final

import pytest


pytestmark = pytest.mark.install_cli

RUN_S: Final = 3600.0


def _install_dir() -> Path:
    raw = os.environ.get('OP_TEST_INSTALL_DIR', '')
    assert raw, (
        'OP_TEST_INSTALL_DIR names the folder of the install to drive (tier py-install-cli sets it)'
    )
    path = Path(raw)
    assert (path / 'openprocessor').is_file(), f'no openprocessor command line in {path}'
    return path


def _cli(*args: str, timeout: float = RUN_S) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k != 'OP_PROJECT'}
    return subprocess.run(  # nosec B603  fixed argv, the install's own CLI
        [str(_install_dir() / 'openprocessor'), *args],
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
    password = (_install_dir() / 'secrets' / 'backup' / 'local' / 'repository_password').read_text()
    assert password not in done.stdout
