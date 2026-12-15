"""The seed refuses a store that holds project folders of an earlier database (gate red 2)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from scripts.curation import seed_live_harness
from scripts.curation.harness_store_guard import refusal_message, stale_project_folders


if TYPE_CHECKING:
    from pathlib import Path


def _folder(root: Path, key: int, *, with_file: bool) -> Path:
    folder = root / str(key) / 'originals' / 'ab'
    folder.mkdir(parents=True)
    if with_file:
        (folder / 'abcdef').write_bytes(b'photo')
    return root / str(key)


def test_a_folder_with_files_and_no_project_is_stale(tmp_path: Path) -> None:
    kept = _folder(tmp_path, 1, with_file=True)
    stale = _folder(tmp_path, 2, with_file=True)
    assert stale_project_folders(tmp_path, {1}) == [stale]
    assert kept.exists()


def test_a_fresh_database_with_a_used_store_is_refused_by_name(tmp_path: Path) -> None:
    _folder(tmp_path, 1, with_file=True)
    _folder(tmp_path, 3, with_file=True)
    stale = stale_project_folders(tmp_path, set())
    message = refusal_message(stale, tmp_path)
    assert [f.name for f in stale] == ['1', '3']
    assert '1, 3' in message
    assert 'docker/test/verify-data' in message


def test_an_empty_leftover_of_a_deleted_project_is_not_stale(tmp_path: Path) -> None:
    _folder(tmp_path, 5, with_file=False)
    assert stale_project_folders(tmp_path, set()) == []


def test_a_missing_or_empty_store_is_fine(tmp_path: Path) -> None:
    assert stale_project_folders(tmp_path / 'absent', set()) == []
    assert stale_project_folders(tmp_path, {1}) == []


@pytest.mark.parametrize('key', [1, 40])
def test_a_known_project_folder_is_never_stale(tmp_path: Path, key: int) -> None:
    _folder(tmp_path, key, with_file=True)
    assert stale_project_folders(tmp_path, {key}) == []


class _Source:
    def __init__(self, *lock_keys: int) -> None:
        self.lock_keys = lock_keys

    def read_all(self) -> tuple[list[Any], frozenset[str]]:
        return [SimpleNamespace(lock_key=k) for k in self.lock_keys], frozenset()


@pytest.mark.asyncio
async def test_the_seed_exits_on_a_store_of_another_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _folder(tmp_path, 1, with_file=True)
    monkeypatch.setattr(seed_live_harness, 'PostgresProjectSource', lambda: _Source())
    with pytest.raises(SystemExit) as refused:
        await seed_live_harness.require_store_matches_database(tmp_path)
    assert refused.value.code == 2


@pytest.mark.asyncio
async def test_the_seed_accepts_a_store_of_its_own_projects(  # smoke: the seed accepts a store of its own projects
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _folder(tmp_path, 1, with_file=True)
    monkeypatch.setattr(seed_live_harness, 'PostgresProjectSource', lambda: _Source(1))
    await seed_live_harness.require_store_matches_database(tmp_path)
