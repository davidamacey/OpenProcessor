"""Under xdist a run that selects ``db`` tests keeps a module on one worker, so its seed is built once.

Runs pytest in a subprocess on a planted tree: a module-scoped fixture appends a line to a file each
time it is built, and the file's line count is the number of workers that built it."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'tests' / 'fixtures'
TESTS_PER_MODULE = 6

_MODULE = """
import os
import pytest

pytestmark = {marks}


@pytest.fixture(scope='module')
def seed():
    with open(os.environ['SEED_LOG'], 'a') as log:
        log.write('{name}\\n')


""" + ''.join(f'def test_{i}(seed):\n    assert True\n\n\n' for i in range(TESTS_PER_MODULE))


def _run(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # fixed argv, our own interpreter
        [sys.executable, '-m', 'pytest', '-p', 'no:cacheprovider', '--rootdir', str(root), *args],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
        env={'PYTHONPATH': str(FIXTURES), 'PATH': '/usr/bin', 'SEED_LOG': str(root / 'seed.log')},
    )


def _plant(root: Path, db_names: tuple[str, ...] = ('a', 'b')) -> None:
    tests = root / 'tests'
    tests.mkdir()
    (tests / 'conftest.py').write_text("pytest_plugins = ['db_xdist_grouping']\n")
    (root / 'pytest.ini').write_text('[pytest]\nmarkers = db: needs a database\n')
    for name in db_names:
        (tests / f'test_db_{name}.py').write_text(
            _MODULE.format(marks='pytest.mark.db', name=f'db_{name}')
        )
    (tests / 'test_plain.py').write_text(_MODULE.format(marks='[]', name='plain'))


def _builds(root: Path) -> dict[str, int]:
    names = (root / 'seed.log').read_text().split()
    return {name: names.count(name) for name in set(names)}


def test_a_db_module_is_built_on_one_worker(tmp_path: Path) -> None:
    _plant(tmp_path)
    result = _run(tmp_path, '-n', '3', '-m', 'db', '-q')
    assert result.returncode == 0, result.stdout + result.stderr
    assert _builds(tmp_path) == {'db_a': 1, 'db_b': 1}


def test_a_run_without_db_tests_keeps_the_default_balancing(tmp_path: Path) -> None:
    _plant(tmp_path)
    result = _run(tmp_path, '-n', '3', '-m', 'not db', '-q')
    assert result.returncode == 0, result.stdout + result.stderr
    assert _builds(tmp_path)['plain'] > 1


def test_an_explicit_distribution_mode_is_left_alone(tmp_path: Path) -> None:
    _plant(tmp_path)
    result = _run(tmp_path, '-n', '3', '--dist', 'each', '-m', 'db', '-q')
    assert result.returncode == 0, result.stdout + result.stderr
    assert _builds(tmp_path)['db_a'] == 3


DURATIONS = '.test_durations_db'


def _plant_durations(root: Path, seconds_by_file: dict[str, float]) -> None:
    """pytest-split's format: test id to seconds, one entry per test."""
    timings = {
        f'tests/test_db_{name}.py::test_{i}': seconds / TESTS_PER_MODULE
        for name, seconds in seconds_by_file.items()
        for i in range(TESTS_PER_MODULE)
    }
    (root / DURATIONS).write_text(json.dumps(timings))


def _received_order(root: Path) -> list[str]:
    """Files in the order the single worker built their seeds, which is the order it was handed them."""
    names: list[str] = []
    for name in (root / 'seed.log').read_text().split():
        if name not in names:
            names.append(name)
    return names


def test_the_heaviest_file_is_handed_out_first(tmp_path: Path) -> None:
    _plant(tmp_path, ('a', 'b', 'c'))
    _plant_durations(tmp_path, {'a': 1, 'b': 100, 'c': 10})
    result = _run(tmp_path, '-n', '1', '-m', 'db', '-q')
    assert result.returncode == 0, result.stdout + result.stderr
    assert _received_order(tmp_path) == ['db_b', 'db_c', 'db_a']


def test_an_explicit_loadfile_run_gets_the_same_order(tmp_path: Path) -> None:
    _plant(tmp_path, ('a', 'b', 'c'))
    _plant_durations(tmp_path, {'a': 1, 'b': 100, 'c': 10})
    result = _run(tmp_path, '-n', '1', '--dist', 'loadfile', '-m', 'db', '-q')
    assert result.returncode == 0, result.stdout + result.stderr
    assert _received_order(tmp_path) == ['db_b', 'db_c', 'db_a']


def test_a_file_with_no_timing_counts_as_the_median_file(tmp_path: Path) -> None:
    _plant(tmp_path, ('a', 'b', 'c', 'd'))
    _plant_durations(tmp_path, {'a': 1, 'b': 100, 'c': 10})
    result = _run(tmp_path, '-n', '1', '-m', 'db', '-q')
    assert result.returncode == 0, result.stdout + result.stderr
    assert _received_order(tmp_path) == ['db_b', 'db_c', 'db_d', 'db_a']


def test_with_no_durations_file_the_collection_order_is_kept(tmp_path: Path) -> None:
    _plant(tmp_path, ('a', 'b', 'c'))
    result = _run(tmp_path, '-n', '1', '-m', 'db', '-q')
    assert result.returncode == 0, result.stdout + result.stderr
    assert _received_order(tmp_path) == ['db_a', 'db_b', 'db_c']


def test_a_run_without_db_tests_is_not_reordered(tmp_path: Path) -> None:
    _plant(tmp_path, ('a', 'b', 'c'))
    _plant_durations(tmp_path, {'a': 1, 'b': 100, 'c': 10})
    (tmp_path / 'tests' / 'test_plain.py').write_text(_MODULE.format(marks='[]', name='plain'))
    result = _run(tmp_path, '-n', '1', '--dist', 'loadfile', '-m', 'not db', '-q')
    assert result.returncode == 0, result.stdout + result.stderr
    assert _received_order(tmp_path) == ['plain']
