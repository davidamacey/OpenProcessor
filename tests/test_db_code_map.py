"""What a db run collects (``fixtures.db_files``) and what it records (``fixtures.db_code_map``), without a database."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
from fixtures import db_code_map, db_files


pytest_plugins = ['pytester']


@pytest.mark.parametrize(
    ('expression', 'needed'),
    [
        ('db', True),
        ('db and not events_server', True),
        ('events_server', True),
        ('', False),
        ('not live and not db', False),
        ('db or native', False),
        # true for a test with some of the other marks: neither none of them nor all of them
        ('live and not live_serial', False),
        ('live and live_serial and not live_s3 and not live_burn', False),
        ('db or (live and not live_serial)', False),
        ('db and not native', True),
    ],
)
def test_only_an_expression_that_needs_the_marker_leaves_files_out(
    expression: str, needed: bool
) -> None:
    assert db_files.needs_db_mark(expression) is needed


@pytest.mark.parametrize(
    ('expression', 'excluded'),
    [
        ('not live and not families and not db and not native and not differential', True),
        ('live and not db', True),
        ('not live', False),
        ('', False),
        ('db', False),
        ('events_server', False),
        ('not db or events_server', False),
    ],
)
def test_only_an_expression_that_selects_no_db_test_leaves_the_all_db_files_out(
    expression: str, excluded: bool
) -> None:
    assert db_files.excludes_db_mark(expression) is excluded


def test_a_file_read_as_all_db_carries_the_mark_on_its_module() -> None:
    """The text is read in every worker; here the same files are parsed, so that a mark inside a string, one
    replaced further down or one behind a condition leaves no other test out of the offline run."""
    found = [p for p in Path(__file__).parent.rglob('test_*.py') if db_files.is_all_db(p)]
    assert len(found) > 500, 'the files of the db tier are no longer recognised'
    wrong = []
    for path in found:
        marks = [
            node.value
            for node in ast.parse(path.read_text(encoding='utf-8')).body
            if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'pytestmark'
        ]
        listed = marks[0].elts if marks and isinstance(marks[0], ast.List) else marks
        if len(marks) != 1 or 'pytest.mark.db' not in map(ast.unparse, listed):
            wrong.append(str(path))
    assert not wrong


@pytest.fixture
def project(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> pytest.Pytester:
    monkeypatch.setenv('PYTHONPATH', str(Path(__file__).parent))
    pytester.makepyprojecttoml(
        '[tool.pytest.ini_options]\nmarkers = ["db: d", "events_server: e"]\npythonpath = ["."]\n'
    )
    pytester.mkpydir('src')
    pytester.path.joinpath('src/things.py').write_text(
        'class Box:\n    def used(self):\n        return [n for n in (1, 2)]\n    def unused(self):\n        pass\n'
        'def shared():\n    def inner():\n        return 1\n    return inner()\n'
    )
    pytester.makepyfile(
        test_one='import pytest\nfrom src import things\npytestmark = pytest.mark.db\n'
        'def test_a():\n    assert things.Box().used() and things.shared()\n',
        test_two='import pytest\nfrom src import things\npytestmark = pytest.mark.db\n'
        'def test_b():\n    assert things.shared()\n',
        test_plain='raise RuntimeError("a db run must not import this file")\n',
    )
    return pytester


_PLUGINS = ('-p', 'fixtures.db_files', '-p', 'fixtures.db_code_map', '--no-cov')


@pytest.mark.parametrize('workers', [(), ('-n', '2', '--dist', 'loadfile')])
def test_a_run_records_the_functions_of_each_file(
    project: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, workers: tuple[str, ...]
) -> None:
    out = project.path / 'cache' / 'map.json'
    monkeypatch.setenv(db_code_map.MAP_ENV, str(out))
    result = project.runpytest_subprocess(*_PLUGINS, '-m', 'db', *workers)
    result.assert_outcomes(passed=2)
    stored = json.loads(out.read_text())
    ran = {file: {stored['functions'][i] for i in used} for file, used in stored['tests'].items()}
    assert ran == {
        'test_one.py': {'src/things.py::Box.used', 'src/things.py::shared'},
        'test_two.py': {'src/things.py::shared'},
    }


def test_the_list_narrows_the_run_and_a_missing_file_stops_it(
    project: pytest.Pytester, tmp_path_factory: pytest.TempPathFactory
) -> None:
    listed = tmp_path_factory.mktemp('elsewhere') / 'list.txt'
    listed.write_text('test_two.py\n')
    result = project.runpytest_subprocess(*_PLUGINS, '-m', 'db', f'--db-files={listed}')
    result.assert_outcomes(passed=1)
    listed.write_text('test_gone.py\n')
    result = project.runpytest_subprocess(*_PLUGINS, '-m', 'db', f'--db-files={listed}')
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    result.stderr.fnmatch_lines(['*test_gone.py*'])


def test_a_run_without_db_tests_imports_no_all_db_file_unless_it_is_named(
    project: pytest.Pytester,
) -> None:
    project.makepyfile(
        test_one='import pytest\npytestmark = [pytest.mark.db]\nraise RuntimeError("not to be imported")\n',
        test_plain='import pytest\n@pytest.mark.db\ndef test_c():\n    assert 0\ndef test_d():\n    pass\n',
    )
    result = project.runpytest_subprocess(*_PLUGINS, '-m', 'not db')
    result.assert_outcomes(passed=1, deselected=1)
    result = project.runpytest_subprocess(*_PLUGINS, '-m', 'not db', 'test_two.py')
    result.assert_outcomes(deselected=1)


def test_a_failed_file_keeps_what_it_ran_before(tmp_path: Path) -> None:
    path = tmp_path / 'map.json'
    db_code_map.merge_into(path, {'t.py': ['a::x', 'a::y'], 'u.py': ['a::z']}, set())
    db_code_map.merge_into(path, {'t.py': ['a::x']}, {'t.py'})
    assert json.loads(path.read_text()) == {
        'functions': ['a::x', 'a::y', 'a::z'],
        'tests': {'t.py': [0, 1], 'u.py': [2]},
    }
    db_code_map.merge_into(path, {'t.py': ['a::x']}, set())
    assert json.loads(path.read_text())['tests']['t.py'] == [0]
