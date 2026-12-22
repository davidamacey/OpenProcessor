"""A run that gives ``-n`` and no ``--dist`` gets ``worksteal``, not xdist's ``load``.

``load`` hands each worker a contiguous block of the collection and cannot take a block back, so the
installer folder (the slowest tests, all in a row) ended up on a few workers while the others were
idle. Runs pytest in a subprocess on a planted tree whose conftest writes down the mode it got."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


FIXTURES = Path(__file__).resolve().parents[1] / 'tests' / 'fixtures'

_CONFTEST = """
import os
from pathlib import Path

import pytest

pytest_plugins = ['db_xdist_grouping']


@pytest.hookimpl(trylast=True)
def pytest_configure(config):
    if not hasattr(config, 'workerinput'):
        Path(os.environ['DIST_LOG']).write_text(getattr(config.option, 'dist', 'absent'))
"""


def _mode(root: Path, *args: str) -> str:
    """The ``--dist`` mode a run of the planted tree with ``args`` ends up in; the run must pass."""
    tests = root / 'tests'
    tests.mkdir()
    (tests / 'conftest.py').write_text(_CONFTEST)
    (tests / 'test_plain.py').write_text('def test_ok():\n    assert True\n')
    (tests / 'test_db.py').write_text(
        'import pytest\n\n\n@pytest.mark.db\ndef test_ok():\n    assert True\n'
    )
    (root / 'pytest.ini').write_text('[pytest]\nmarkers = db: needs a database\n')
    log = root / 'dist.log'
    result = subprocess.run(  # fixed argv, our own interpreter
        [sys.executable, '-m', 'pytest', '-p', 'no:cacheprovider', '--rootdir', str(root), *args],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
        env={'PYTHONPATH': str(FIXTURES), 'PATH': '/usr/bin', 'DIST_LOG': str(log)},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return log.read_text()


def test_a_parallel_run_that_names_no_mode_steals_work(tmp_path: Path) -> None:
    assert _mode(tmp_path, '-n', '2', '-m', 'not db') == 'worksteal'


def test_an_automatic_worker_count_steals_work_too(tmp_path: Path) -> None:
    assert _mode(tmp_path, '-n', 'auto', '--maxprocesses', '2', '-m', 'not db') == 'worksteal'


def test_a_named_mode_is_kept(tmp_path: Path) -> None:
    assert _mode(tmp_path, '-n', '2', '--dist', 'load', '-m', 'not db') == 'load'


def test_a_db_run_is_still_distributed_by_file(tmp_path: Path) -> None:
    assert _mode(tmp_path, '-n', '2', '-m', 'db') == 'loadfile'


def test_a_serial_run_stays_serial(tmp_path: Path) -> None:
    assert _mode(tmp_path, '-m', 'not db') == 'no'


def test_a_run_without_xdist_is_untouched(tmp_path: Path) -> None:
    assert _mode(tmp_path, '-p', 'no:xdist', '-m', 'not db') == 'absent'
