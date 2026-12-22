"""Which db tests a change selects (``scripts/test/affected_db_tests.py``, ``scripts/test/_code_diff.py``)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts' / 'test'))

import _code_diff
import affected_db_tests as affected


DB = 'import pytest\npytestmark = pytest.mark.db\n'

TREE = {
    'src/__init__.py': '',
    'src/settings.py': 'LIMIT = 5\n',
    'src/albums.py': (
        'from src.settings import LIMIT\n\ndef add(x):\n    return x + LIMIT\n\ndef drop(x):\n    return x\n'
    ),
    'src/sends.py': 'from src import albums\n\ndef send(x):\n    return albums.add(x)\n',
    'scripts/fill.py': 'from src import sends\n',
    'tests/conftest.py': 'def app():\n    from src import sends\n',
    'tests/test_plain.py': 'from src import albums\n',
    'tests/db/_world.py': 'ROWS = 3\n',
    'tests/db/test_albums.py': f'{DB}from src import albums\n',
    'tests/db/test_sends.py': f'{DB}from db._world import ROWS\nfrom src import sends\n',
    'tests/db/test_fill.py': f"{DB}SCRIPT = 'scripts/fill.py'\nDATA = 'cities.tsv'\n",
    'tests/db/test_patch.py': f"{DB}TARGET = 'src.albums.drop'\n",
}
ALL_DB = {rel for rel in TREE if rel.startswith('tests/db/test_')}
RAN = {
    'tests/db/test_albums.py': frozenset({'src/albums.py::add', 'src/albums.py::drop'}),
    'tests/db/test_sends.py': frozenset({'src/sends.py::send', 'src/albums.py::add'}),
    'tests/db/test_fill.py': frozenset[str](),
    'tests/db/test_patch.py': frozenset({'src/albums.py::drop'}),
}


def _select(
    edits: dict[str, str],
    *changed: str,
    ran: dict[str, frozenset[str]] | None = None,
    gone: str | None = None,
) -> affected.Selection:
    now = {rel: text for rel, text in {**TREE, **edits}.items() if rel != gone}
    graph = affected.Graph({rel: affected.read_facts(text, rel) for rel, text in now.items()})
    code_map = None if ran is None else affected.CodeMap(ran)
    selector = affected.Selector(graph, code_map, TREE.get, now.__getitem__)
    return selector.select([*edits, *changed])


def _edit(rel: str, old: str, new: str) -> dict[str, str]:
    assert old in TREE[rel]
    return {rel: TREE[rel].replace(old, new)}


def test_without_a_map_every_test_that_imports_the_file_is_chosen() -> None:
    chosen = _select(_edit('src/albums.py', 'x + LIMIT', 'x - LIMIT'))
    assert set(chosen.tests) == ALL_DB
    assert 'no code map' in chosen.reason


def test_a_changed_function_chooses_the_tests_that_ran_it() -> None:
    chosen = _select(_edit('src/albums.py', '    return x\n', '    return -x\n'), ran=RAN)
    assert set(chosen.tests) == {'tests/db/test_albums.py', 'tests/db/test_patch.py'}


def test_a_comment_chooses_nothing() -> None:
    assert not _select(_edit('src/albums.py', 'def drop', '# why\ndef drop'), ran=RAN).tests


def test_a_changed_constant_chooses_the_tests_that_ran_its_importers() -> None:
    chosen = _select(_edit('src/settings.py', '5', '6'), ran=RAN)
    assert set(chosen.tests) >= {
        'tests/db/test_albums.py',
        'tests/db/test_sends.py',
        'tests/db/test_patch.py',
    }


def test_a_test_file_the_map_has_not_seen_is_chosen_by_its_imports() -> None:
    unseen = {rel: ran for rel, ran in RAN.items() if rel != 'tests/db/test_sends.py'}
    chosen = _select(_edit('src/albums.py', '    return x\n', '    return -x\n'), ran=unseen)
    assert 'tests/db/test_sends.py' in chosen.tests


def test_a_script_a_test_runs_by_its_path_chooses_that_test() -> None:
    chosen = _select({'scripts/fill.py': 'def main():\n    return 1\n'}, ran=RAN)
    assert set(chosen.tests) == {'tests/db/test_fill.py'}


def test_a_test_helper_chooses_the_tests_that_import_it() -> None:
    assert set(_select({'tests/db/_world.py': 'ROWS = 4\n'}, ran=RAN).tests) == {
        'tests/db/test_sends.py'
    }


def test_a_data_file_chooses_the_tests_that_name_it() -> None:
    assert set(_select({}, 'tests/db/data/cities.tsv', ran=RAN).tests) == {'tests/db/test_fill.py'}


def test_a_deleted_module_chooses_the_tests_that_still_use_it() -> None:
    chosen = _select({}, 'src/albums.py', ran=RAN, gone='src/albums.py')
    assert {'tests/db/test_albums.py', 'tests/db/test_sends.py'} <= set(chosen.tests)


@pytest.mark.parametrize(
    'path',
    [
        'src/db/migrations/versions/0110_new.py',
        'tests/conftest.py',
        'tests/fixtures/postgres.py',
        'requirements/requirements.txt',
        'src/data/unknown.bin',
    ],
)
def test_what_every_test_uses_or_nobody_knows_is_the_whole_tier(path: str) -> None:
    assert _select({}, path, ran=RAN).whole


@pytest.mark.parametrize('path', ['frontend/src/app.ts', 'docs/x.md', 'engine/a.rs', 'phone/b.kt'])
def test_a_tree_no_db_test_reads_chooses_nothing(path: str) -> None:
    chosen = _select({}, path, ran=RAN)
    assert not chosen.whole
    assert not chosen.tests


def test_the_whole_repository_is_read_without_an_unknown_file() -> None:
    graph = affected.load_graph()
    assert graph.importers['src/db/session.py']
    assert graph.facts['tests/db/test_migrations.py'].db_marked


@pytest.mark.parametrize(
    ('new', 'functions', 'added', 'module_level'),
    [
        ('def f(x):\n    return 2\n', {'f'}, False, False),
        ('def f(x, y=1):\n    return 1\n', {'f'}, False, False),
        ('def f(x):\n    "doc"\n    return 1  # note\n', set(), False, False),
        ('import os\ndef f(x):\n    return 1\n', set(), False, False),
        ('def f(x):\n    return 1\ndef g():\n    pass\n', set(), True, False),
        ('@route\ndef f(x):\n    return 1\n', set(), False, True),
        ('N = 1\ndef f(x):\n    return 1\n', set(), False, True),
        ('class A:\n    n = 1\ndef f(x):\n    return 1\n', set(), False, True),
        ('', {'f'}, False, False),
    ],
)
def test_code_diff(new: str, functions: set[str], added: bool, module_level: bool) -> None:
    change = _code_diff.compare('def f(x):\n    return 1\n', new)
    assert change == _code_diff.Change(frozenset(functions), added, module_level)


def test_code_diff_names_a_method_by_its_class_and_takes_a_cached_function_as_module_level() -> (
    None
):
    old = 'class A:\n    def m(self):\n        return 1\n@cache\ndef c():\n    return 1\n'
    assert _code_diff.compare(old, old.replace('        return 1', '        return 2')) == (
        _code_diff.Change(frozenset({'A.m'}), False, False)
    )
    assert _code_diff.compare(old, old.replace('c():\n    return 1', 'c():\n    return 2')) == (
        _code_diff.Change(frozenset(), False, True)
    )
