"""Under xdist a run that selects ``db`` tests keeps a module on one worker, so its seed is built once.

Runs pytest in a subprocess on a planted tree: a module-scoped fixture appends a line to a file each
time it is built, and the file's line count is the number of workers that built it."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from fixtures.db_xdist_grouping import first_file_per_recipe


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
    size_log = root / 'size.jsonl'
    extra = {'OP_TEST_DB_SIZE_LOG': str(size_log)} if size_log.is_file() else {}
    return subprocess.run(  # fixed argv, our own interpreter
        [sys.executable, '-m', 'pytest', '-p', 'no:cacheprovider', '--rootdir', str(root), *args],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
        env={
            'PYTHONPATH': str(FIXTURES),
            'PATH': '/usr/bin',
            'SEED_LOG': str(root / 'seed.log'),
            **extra,
        },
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


# --- one file per recipe first ------------------------------------------------------------------------

_SEED_CLASS = """
class _Seed:
    def __init__(self, recipe_id, on=None):
        self.recipe_id, self.on = recipe_id, on

"""


def _plant_seeded(root: Path, seeds: dict[str, str]) -> None:
    """One db module per entry; the value is the module's declaration, ``PG_SEED = ...``."""
    tests = root / 'tests'
    tests.mkdir()
    (tests / 'conftest.py').write_text("pytest_plugins = ['db_xdist_grouping']\n")
    (root / 'pytest.ini').write_text('[pytest]\nmarkers = db: needs a database\n')
    for name, declaration in seeds.items():
        body = _MODULE.format(marks='pytest.mark.db', name=f'db_{name}')
        (tests / f'test_db_{name}.py').write_text(
            body.replace('\n\n\n', _SEED_CLASS + declaration + '\n\n\n', 1)
        )


def _plant_size_log(root: Path, build_s_by_file: dict[str, float]) -> None:
    """The wave run's size log: one line per module with the seconds its setup spent building."""
    lines = [
        json.dumps({'module': f'test_db_{name}', 'database': 'x', 'bytes': 1, 'build_s': seconds})
        for name, seconds in build_s_by_file.items()
    ]
    (root / 'size.jsonl').write_text('\n'.join(lines) + '\n')


def test_the_first_file_of_each_recipe_goes_before_the_rest_heaviest_first(tmp_path: Path) -> None:
    """Five files over two recipes: two workers start the two builds that every later file waits for."""
    _plant_seeded(
        tmp_path,
        {
            'a': "PG_SEED = _Seed('one')",
            'b': "PG_SEED = _Seed('one')",
            'c': "PG_SEED = _Seed('two')",
            'd': "PG_SEED = _Seed('two')",
            'e': "PG_SEED = _Seed('two')",
        },
    )
    _plant_durations(tmp_path, {'a': 1, 'b': 2, 'c': 10, 'd': 3, 'e': 4})
    _plant_size_log(tmp_path, {'b': 300, 'c': 300, 'a': 5})
    result = _run(tmp_path, '-n', '1', '-m', 'db', '-q')
    assert result.returncode == 0, result.stdout + result.stderr
    # by weight: c e d b a; the first file of 'two' is c, of 'one' is b: they lead, c before b
    assert _received_order(tmp_path) == ['db_c', 'db_b', 'db_e', 'db_d', 'db_a']


def test_a_warm_run_does_not_hide_how_long_the_seed_takes_to_build(tmp_path: Path) -> None:
    _plant_seeded(tmp_path, {'a': "PG_SEED = _Seed('one')", 'b': "PG_SEED = _Seed('two')"})
    _plant_durations(tmp_path, {'a': 9, 'b': 1})
    _plant_size_log(tmp_path, {'b': 300})
    with (tmp_path / 'size.jsonl').open('a') as log:
        log.write(json.dumps({'module': 'test_db_b', 'result': 'hit', 'build_s': 0.0}) + '\n')
    result = _run(tmp_path, '-n', '1', '-m', 'db', '-q')
    assert result.returncode == 0, result.stdout + result.stderr
    assert _received_order(tmp_path) == ['db_b', 'db_a']


def test_the_other_files_of_a_slow_recipe_wait_behind_work_that_needs_no_build() -> None:
    one = SimpleNamespace(recipe_id='one', on=None)
    seconds = {'a': 400.0, 'b': 350.0, 'c': 200.0, 'd': 150.0, 'e': 5.0}
    order = [
        first_file_per_recipe(
            list(seconds), {'a': [one], 'b': [one]}, {'a': 300.0}, seconds.__getitem__, workers
        )
        for workers in (1, 2, 3)
    ]
    # c and d fill the 300 s the second worker has while 'one' is built; a third worker takes e too
    assert order == [list('abcde'), list('acdbe'), list('acdeb')]


def test_a_layered_file_counts_under_its_parent_until_the_parent_has_a_file(tmp_path: Path) -> None:
    _plant_seeded(
        tmp_path,
        {
            'k': "PG_SEED = _Seed('kid', on=_Seed('parent'))",
            'p': "PG_SEED = _Seed('parent')",
            'q': "PG_SEED = _Seed('parent')",
            'x': "PG_SEED = _Seed('other')",
        },
    )
    _plant_durations(tmp_path, {'k': 10, 'q': 5, 'x': 3, 'p': 1})
    _plant_size_log(tmp_path, {'k': 200, 'x': 100})
    result = _run(tmp_path, '-n', '1', '-m', 'db', '-q')
    assert result.returncode == 0, result.stdout + result.stderr
    # k builds 'parent' on its way to 'kid', so the files of 'parent' (q, p) keep their places behind
    assert _received_order(tmp_path) == ['db_k', 'db_x', 'db_q', 'db_p']


def test_a_layered_file_gets_its_own_place_once_the_parent_has_an_earlier_file(
    tmp_path: Path,
) -> None:
    _plant_seeded(
        tmp_path,
        {
            'p': "PG_SEED = _Seed('parent')",
            'k': "PG_SEED = _Seed('kid', on=_Seed('parent'))",
            'x': "PG_SEED = _Seed('other')",
            'y': "PG_SEED = _Seed('other')",
        },
    )
    _plant_durations(tmp_path, {'p': 10, 'y': 8, 'x': 7, 'k': 1})
    _plant_size_log(tmp_path, {'p': 90, 'y': 90, 'k': 90})
    result = _run(tmp_path, '-n', '1', '-m', 'db', '-q')
    assert result.returncode == 0, result.stdout + result.stderr
    # p leads for 'parent', y for 'other', then k for 'kid' (its parent has a file ahead of it); x waits
    assert _received_order(tmp_path) == ['db_p', 'db_y', 'db_k', 'db_x']


def test_a_module_that_declares_no_seed_keeps_its_place_between_the_rest(tmp_path: Path) -> None:
    _plant_seeded(
        tmp_path,
        {'a': "PG_SEED = _Seed('one')", 'b': 'PG_SEED = None', 'c': "PG_SEED = _Seed('one')"},
    )
    _plant_durations(tmp_path, {'a': 1, 'b': 5, 'c': 10})
    _plant_size_log(tmp_path, {'c': 100, 'a': 100})
    result = _run(tmp_path, '-n', '1', '-m', 'db', '-q')
    assert result.returncode == 0, result.stdout + result.stderr
    assert _received_order(tmp_path) == ['db_c', 'db_b', 'db_a']


def test_without_a_durations_file_the_slow_first_file_of_each_recipe_still_goes_first(
    tmp_path: Path,
) -> None:
    _plant_seeded(
        tmp_path,
        {
            'a': "PG_SEED = _Seed('one')",
            'b': "PG_SEED = _Seed('one')",
            'c': "PG_SEED = _Seed('two')",
        },
    )
    _plant_size_log(tmp_path, {'a': 100, 'c': 100})
    result = _run(tmp_path, '-n', '1', '-m', 'db', '-q')
    assert result.returncode == 0, result.stdout + result.stderr
    assert _received_order(tmp_path) == ['db_a', 'db_c', 'db_b']


def test_a_light_first_file_does_not_jump_ahead_of_a_heavy_one(tmp_path: Path) -> None:
    _plant_seeded(
        tmp_path,
        {
            'w': "PG_SEED = _Seed('one')",
            'x': "PG_SEED = _Seed('one')",
            'y': "PG_SEED = _Seed('two')",
        },
    )
    _plant_durations(tmp_path, {'w': 10, 'x': 8, 'y': 1})
    _plant_size_log(tmp_path, {'w': 300, 'y': 5})  # y's seed builds in 5 s: not worth leading
    result = _run(tmp_path, '-n', '1', '-m', 'db', '-q')
    assert result.returncode == 0, result.stdout + result.stderr
    assert _received_order(tmp_path) == ['db_w', 'db_x', 'db_y']


def test_without_a_size_log_the_heaviest_first_order_is_kept(tmp_path: Path) -> None:
    _plant_seeded(
        tmp_path,
        {
            'w': "PG_SEED = _Seed('one')",
            'x': "PG_SEED = _Seed('one')",
            'y': "PG_SEED = _Seed('two')",
        },
    )
    _plant_durations(tmp_path, {'w': 10, 'x': 8, 'y': 1})
    result = _run(tmp_path, '-n', '1', '-m', 'db', '-q')
    assert result.returncode == 0, result.stdout + result.stderr
    assert _received_order(tmp_path) == ['db_w', 'db_x', 'db_y']


def test_an_explicit_durations_path_names_the_file_the_order_comes_from(tmp_path: Path) -> None:
    _plant(tmp_path, ('a', 'b', 'c'))
    timings = {f'tests/test_db_c.py::test_{i}': 100.0 for i in range(TESTS_PER_MODULE)}
    timings |= {f'tests/test_db_a.py::test_{i}': 1.0 for i in range(TESTS_PER_MODULE)}
    (tmp_path / 'custom.json').write_text(json.dumps(timings))
    for args in (('--durations-path', 'custom.json'), ('--durations-path=custom.json',)):
        (tmp_path / 'seed.log').unlink(missing_ok=True)
        result = _run(tmp_path, '-n', '1', '-m', 'db', '-q', *args)
        assert result.returncode == 0, result.stdout + result.stderr
        assert _received_order(tmp_path) == ['db_c', 'db_b', 'db_a']  # b: the median file
