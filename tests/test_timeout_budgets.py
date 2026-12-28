"""A unit test has the short default of ``pyproject.toml``; a tier marker or a ``timeout`` marker gives more.

Runs pytest in a subprocess on a planted tree whose ini default is one second, with the plugin and without
it, so the budget is proved on both sides: the same long test times out under the default and finishes
under the plugin's budget."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest
from fixtures import timeout_budgets


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'tests' / 'fixtures'
PAUSE_S = 2.5

_TESTS = f"""
import time

import pytest


def test_unit():
    time.sleep({PAUSE_S})


@pytest.mark.db
def test_tier():
    time.sleep({PAUSE_S})


@pytest.mark.db
@pytest.mark.timeout(1)
def test_tier_with_its_own_marker():
    time.sleep({PAUSE_S})


@pytest.mark.timeout(10)
def test_unit_with_its_own_marker():
    time.sleep({PAUSE_S})
"""


def _run(root: Path, *, plugin: bool) -> dict[str, str]:
    (root / 'tests').mkdir(exist_ok=True)
    (root / 'tests' / 'test_budgets.py').write_text(_TESTS)
    (root / 'tests' / 'conftest.py').write_text(
        "pytest_plugins = ['timeout_budgets']\n" if plugin else ''
    )
    (root / 'pytest.ini').write_text(
        '[pytest]\ntimeout = 1\ntimeout_method = signal\nmarkers = db: needs a database\n'
    )
    done = subprocess.run(  # fixed argv, our own interpreter
        [sys.executable, '-m', 'pytest', '-p', 'no:cacheprovider', '--rootdir', str(root), '-v'],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
        env={'PYTHONPATH': str(FIXTURES), 'PATH': '/usr/bin'},
    )
    outcome = {}
    for line in done.stdout.splitlines():
        for word in ('PASSED', 'FAILED'):
            if line.startswith('tests/test_budgets.py::') and f' {word}' in line:
                outcome[line.split('::')[1].split(' ')[0]] = word
    return outcome


def test_without_the_budgets_every_long_test_times_out(tmp_path: Path) -> None:
    assert _run(tmp_path, plugin=False) == {
        'test_unit': 'FAILED',
        'test_tier': 'FAILED',
        'test_tier_with_its_own_marker': 'FAILED',
        'test_unit_with_its_own_marker': 'PASSED',
    }


def test_a_tier_marker_gets_the_long_budget_and_a_timeout_marker_is_kept(tmp_path: Path) -> None:
    assert _run(tmp_path, plugin=True) == {
        'test_unit': 'FAILED',
        'test_tier': 'PASSED',
        'test_tier_with_its_own_marker': 'FAILED',
        'test_unit_with_its_own_marker': 'PASSED',
    }


_BUDGET_PROBE = """
import pytest


@pytest.mark.db
def test_budget(request):
    assert request.node.get_closest_marker('timeout').args[0] == EXPECTED
"""


@pytest.mark.parametrize(('asked', 'budget'), [(None, 400), (60, 400), (1200, 1200)])
def test_a_command_line_limit_above_the_long_budget_raises_it(
    tmp_path: Path, asked: int | None, budget: int
) -> None:
    (tmp_path / 'test_probe.py').write_text(_BUDGET_PROBE.replace('EXPECTED', str(budget)))
    (tmp_path / 'pytest.ini').write_text(
        '[pytest]\ntimeout = 120\nmarkers = db: needs a database\n'
    )
    extra = [] if asked is None else ['--timeout', str(asked)]
    done = subprocess.run(  # fixed argv, our own interpreter
        [sys.executable, '-m', 'pytest', '-p', 'no:cacheprovider', '-p', 'timeout_budgets', *extra],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
        env={'PYTHONPATH': str(FIXTURES), 'PATH': '/usr/bin'},
    )
    assert done.returncode == 0, done.stdout


def test_the_make_room_test_has_its_own_long_limit() -> None:
    """It loads every model of the stack and takes 330 to 375 s on the round host: too close to the tier's 400."""
    module = ast.parse((ROOT / 'tests' / 'gpu' / 'test_gpu_make_room.py').read_text())
    name = 'test_a_full_card_makes_room_by_unloading_one_idle_model'
    test = next(n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == name)
    assert [ast.unparse(d) for d in test.decorator_list] == ['pytest.mark.timeout(1200)']


def test_the_installer_and_export_folders_get_the_long_budget() -> None:
    tests = ROOT / 'tests'
    assert timeout_budgets._in_long_folder(tests / 'installer' / 'test_x.py')
    assert timeout_budgets._in_long_folder(tests / 'export' / 'test_x.py')
    assert not timeout_budgets._in_long_folder(tests / 'curation' / 'test_x.py')
