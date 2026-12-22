"""Which offline tests a change selects for the fast loop (``scripts/test/affected_offline_tests.py``)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts' / 'test'))

import affected_db_tests as graph_of
import affected_offline_tests as offline
import tier_inputs


TREE = {
    'src/__init__.py': '',
    'src/a.py': 'X = 1\n',
    'src/b.py': 'from src import a\n',
    'scripts/codegen/check.py': "FILES = ['git', 'ls-files']\n",
    'tests/conftest.py': 'from src import a\n',
    'tests/_scan.py': "ROOT = 1\ndef walk():\n    return ROOT.rglob('*')\n",
    'tests/test_a.py': 'from src import a\n',
    'tests/test_b.py': 'from src import b\n',
    'tests/test_plain.py': 'X = 1\n',
    'tests/test_tmp.py': "def test_x(tmp_path):\n    tmp_path.rglob('*')\n",
    'tests/test_guard.py': "NAME = 'check.py'\n",
    'tests/test_scan.py': 'from tests import _scan\n',
    'tests/test_setup.py': "SETUP = 'setup.sh'\n",
    'tests/test_nginx.py': "CONF = ROOT / 'frontend' / name\n",
}
GUARDS = {'tests/test_guard.py', 'tests/test_scan.py'}


def chosen(*changed: str) -> set[str] | None:
    graph = graph_of.Graph({rel: graph_of.read_facts(text, rel) for rel, text in TREE.items()})
    return offline.select(graph, TREE, list(changed), tier_inputs.load())[0]


@pytest.mark.parametrize(
    ('path', 'tests'),
    [
        ('src/a.py', {'tests/test_a.py', 'tests/test_b.py'}),
        ('src/b.py', {'tests/test_b.py'}),
        ('scripts/lib/setup.sh', {'tests/test_setup.py'}),
        ('phone/ios/App.swift', set()),
        ('frontend/src/x.svelte', {'tests/test_nginx.py'}),
    ],
)
def test_a_change_selects_its_readers_and_the_guards(path: str, tests: set[str]) -> None:
    assert chosen(path) == tests | GUARDS


@pytest.mark.parametrize(
    'path', ['tests/conftest.py', 'pyproject.toml', 'scripts/lib/other.sh', 'new_folder/x.txt']
)
def test_what_every_test_uses_or_no_test_names_selects_the_suite(path: str) -> None:
    assert chosen('src/b.py', path) is None


def test_no_change_selects_nothing() -> None:
    assert chosen() == set()
