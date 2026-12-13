"""What a seed recipe read is recorded, and a change to any of it is noticed (plan 5.3, "The seed key").

The recorder notes the repository files in which Python code started while a recipe ran
(``sys.monitoring`` ``PY_START``, https://docs.python.org/3.12/library/sys.monitoring.html), the files it
opened (the ``open`` audit event, https://docs.python.org/3.12/library/audit_events.html) and the
repository modules those files import, one level deep. A recipe written under ``tmp_path`` stands in for a
repository: the recorder takes the root it watches.
"""

from __future__ import annotations

import importlib.util
import sys
from typing import TYPE_CHECKING

import pytest
from fixtures.seed_recorder import (
    FileRecord,
    Recorder,
    RecorderUnavailableError,
    file_records,
    files_hash,
    files_unchanged,
)


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path
    from types import ModuleType


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / 'src').mkdir()
    (tmp_path / 'src' / 'consts.py').write_text('ROWS = 1000\n')
    (tmp_path / 'src' / 'data.sql').write_text('SELECT 1;\n')
    (tmp_path / 'src' / 'recipe_mod.py').write_text(
        'from consts import ROWS\n'
        '\n'
        'def helper() -> int:\n'
        '    return 2\n'
        '\n'
        'def recipe(conn) -> dict:\n'
        '    return {"rows": ROWS + helper()}\n'
    )
    (tmp_path / 'src' / 'unused.py').write_text('X = 1\n')
    return tmp_path


@pytest.fixture
def recipe_module(repo: Path) -> Iterator[ModuleType]:
    sys.path.insert(0, str(repo / 'src'))
    try:
        spec = importlib.util.spec_from_file_location('recipe_mod', repo / 'src' / 'recipe_mod.py')
        assert spec is not None
        assert spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.path.remove(str(repo / 'src'))
        sys.modules.pop('consts', None)


def _record(repo: Path, module: ModuleType, *, read: str | None = None) -> list[FileRecord]:
    with Recorder(repo) as recorder:
        module.recipe(None)
        if read is not None:
            (repo / read).read_text()
    return recorder.files()


def test_files_the_recipe_ran_are_recorded_and_files_it_did_not_touch_are_not(
    repo: Path, recipe_module: ModuleType
) -> None:
    paths = {r.path for r in _record(repo, recipe_module)}
    assert 'src/recipe_mod.py' in paths
    assert 'src/unused.py' not in paths


def test_a_constants_only_module_is_found_through_the_import_of_a_recorded_file(
    repo: Path, recipe_module: ModuleType
) -> None:
    """No code of ``consts`` starts while the recipe runs; the file that imports it names it."""
    assert 'src/consts.py' in {r.path for r in _record(repo, recipe_module)}


def test_a_data_file_the_recipe_opens_is_recorded(repo: Path, recipe_module: ModuleType) -> None:
    assert 'src/data.sql' in {r.path for r in _record(repo, recipe_module, read='src/data.sql')}


def test_files_outside_the_repository_or_in_a_virtual_environment_are_not_recorded(
    repo: Path, recipe_module: ModuleType, tmp_path_factory: pytest.TempPathFactory
) -> None:
    (repo / '.venv' / 'lib').mkdir(parents=True)
    (repo / '.venv' / 'lib' / 'dep.py').write_text('Y = 1\n')
    outside = tmp_path_factory.mktemp('outside') / 'elsewhere.txt'
    outside.write_text('x')
    with Recorder(repo) as recorder:
        recipe_module.recipe(None)
        (repo / '.venv' / 'lib' / 'dep.py').read_text()
        outside.read_text()
    paths = {r.path for r in recorder.files()}
    assert not any('.venv' in p or 'elsewhere' in p for p in paths)


def test_nothing_is_recorded_outside_the_with_block(repo: Path, recipe_module: ModuleType) -> None:
    with Recorder(repo) as recorder:
        pass
    recipe_module.recipe(None)
    (repo / 'src' / 'data.sql').read_text()
    assert recorder.files() == []


@pytest.mark.parametrize(
    'changed',
    ['src/recipe_mod.py', 'src/consts.py', 'src/data.sql'],
    ids=['recipe', 'import', 'data'],
)
def test_a_change_to_a_recorded_file_is_noticed_and_no_change_is_not(
    repo: Path, recipe_module: ModuleType, changed: str
) -> None:
    records = _record(repo, recipe_module, read='src/data.sql')
    assert files_unchanged(records, repo)
    path = repo / changed
    path.write_text(path.read_text() + '# edited\n')
    assert not files_unchanged(records, repo)


def test_a_touched_file_with_the_same_content_is_unchanged(
    repo: Path, recipe_module: ModuleType
) -> None:
    records = _record(repo, recipe_module)
    path = repo / 'src' / 'consts.py'
    path.write_text(path.read_text())  # a new mtime, the same bytes
    assert files_unchanged(records, repo)


def test_a_recorded_file_that_is_gone_counts_as_changed(
    repo: Path, recipe_module: ModuleType
) -> None:
    records = _record(repo, recipe_module)
    (repo / 'src' / 'consts.py').unlink()
    assert not files_unchanged(records, repo)


def test_the_files_hash_follows_the_content_and_not_the_order_or_the_mtime(repo: Path) -> None:
    (repo / 'a.txt').write_text('a')
    (repo / 'b.txt').write_text('b')
    forward = file_records(['a.txt', 'b.txt'], repo)
    backward = file_records(['b.txt', 'a.txt'], repo)
    assert files_hash(forward) == files_hash(backward)
    (repo / 'a.txt').write_text('A')
    assert files_hash(file_records(['a.txt', 'b.txt'], repo)) != files_hash(forward)


def test_a_record_survives_json(repo: Path) -> None:
    (repo / 'a.txt').write_text('a')
    [record] = file_records(['a.txt'], repo)
    assert FileRecord.from_json(record.to_json()) == record


def test_when_no_monitoring_tool_id_is_free_the_error_names_it(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def busy(_tool: int, _name: str) -> None:
        raise ValueError('tool 3 is already in use')

    monkeypatch.setattr(sys.monitoring, 'use_tool_id', busy)
    with pytest.raises(RecorderUnavailableError, match='tool id'), Recorder(repo):
        pass
