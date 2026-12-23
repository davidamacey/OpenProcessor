"""The ``db`` marker policy: an unmarked database test fails collection, the default selection
holds no ``db`` test. Runs pytest in a subprocess on a planted tree."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / 'tests'


def _pytest(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # fixed argv, our own interpreter
        [sys.executable, '-m', 'pytest', '-p', 'no:cacheprovider', '--rootdir', str(cwd), *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
        env={'PYTHONPATH': str(TESTS), 'PATH': '/usr/bin'},
    )


def _plant(root: Path, body: str, *, where: str) -> Path:
    tests = root / 'tests' / where if where else root / 'tests'
    tests.mkdir(parents=True)
    (root / 'tests' / 'conftest.py').write_text(
        "import pytest\npytest_plugins = ['fixtures.db_marker_policy']\n\n"
        '@pytest.fixture\ndef pg():\n    return None\n'
    )
    (root / 'pytest.ini').write_text('[pytest]\nmarkers = db: needs a database\n')
    (tests / 'test_planted.py').write_text(body)
    return root


def test_unmarked_test_under_tests_db_fails_collection(tmp_path: Path) -> None:
    root = _plant(tmp_path, 'def test_x():\n    pass\n', where='db')
    result = _pytest(root, '--collect-only', '-q')
    assert result.returncode != 0
    assert 'lack @pytest.mark.db' in result.stdout + result.stderr
    assert 'test_planted.py::test_x' in result.stdout + result.stderr


def test_unmarked_test_using_pg_fails_collection(tmp_path: Path) -> None:
    root = _plant(tmp_path, 'def test_x(pg):\n    pass\n', where='')
    result = _pytest(root, '--collect-only', '-q')
    assert result.returncode != 0
    assert 'lack @pytest.mark.db' in result.stdout + result.stderr


def test_a_marker_the_file_does_not_name_fails_collection(tmp_path: Path) -> None:
    root = _plant(
        tmp_path, 'from marks import needs\n\n@needs\ndef test_x(pg):\n    pass\n', where=''
    )
    (root / 'tests' / 'marks.py').write_text('import pytest\nneeds = pytest.mark.db\n')
    result = _pytest(root, '--collect-only', '-q')
    assert result.returncode != 0
    assert 'never write `mark.db`' in result.stdout + result.stderr


def test_marked_tests_collect(tmp_path: Path) -> None:
    root = _plant(
        tmp_path,
        'import pytest\npytestmark = pytest.mark.db\n\ndef test_x(pg):\n    pass\n',
        where='db',
    )
    result = _pytest(root, '--collect-only', '-q')
    assert result.returncode == 0, result.stdout + result.stderr


def test_default_selection_contains_no_db_test() -> None:
    """The real tree: the ``addopts`` expression deselects every test under tests/db."""
    result = subprocess.run(  # fixed argv, our own interpreter
        [sys.executable, '-m', 'pytest', 'tests/db', '--collect-only', '-q', '--no-cov'],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    output = result.stdout + result.stderr
    # Under xdist this usage error reaches the run only as `assert not crashitem` on the first test.
    assert 'lack @pytest.mark.db' not in output, output
    selected = [ln for ln in result.stdout.splitlines() if '::' in ln]
    assert selected == []
    # The collection ran to its end and selected nothing. The files it leaves out by their module mark hold db tests
    # only (test_db_code_map.py parses each of them).
    assert result.returncode == pytest.ExitCode.NO_TESTS_COLLECTED, output
