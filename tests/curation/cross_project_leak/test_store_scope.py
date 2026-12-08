"""The sweep's store check: a file a request adds under another project's key is a leak."""

from __future__ import annotations

from typing import TYPE_CHECKING

from curation.cross_project_leak._store_scope import (
    added_outside_project,
    files_of_project,
    store_files,
)


if TYPE_CHECKING:
    from pathlib import Path


def _put(store: Path, rel: str) -> None:
    path = store / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'x')


def test_a_file_under_the_bound_projects_key_is_not_a_leak(tmp_path: Path) -> None:
    before = store_files(tmp_path)
    _put(tmp_path, 'projects/7/derived/crops/a/b.jpg')
    assert added_outside_project(before, store_files(tmp_path), 7) == []


def test_a_file_under_another_projects_key_is_a_leak(tmp_path: Path) -> None:
    before = store_files(tmp_path)
    _put(tmp_path, 'projects/7/derived/crops/a/b.jpg')
    _put(tmp_path, 'projects/8/derived/crops/a/b.jpg')
    assert added_outside_project(before, store_files(tmp_path), 7) == [
        'projects/8/derived/crops/a/b.jpg'
    ]


def test_a_key_that_only_starts_with_the_bound_key_is_a_leak(tmp_path: Path) -> None:
    before = store_files(tmp_path)
    _put(tmp_path, 'projects/70/derived/thumbs/a/b.jpg')
    assert added_outside_project(before, store_files(tmp_path), 7) == [
        'projects/70/derived/thumbs/a/b.jpg'
    ]


def test_a_file_that_was_already_there_is_not_an_addition(tmp_path: Path) -> None:
    _put(tmp_path, 'projects/8/derived/crops/a/b.jpg')
    before = store_files(tmp_path)
    assert added_outside_project(before, store_files(tmp_path), 7) == []


def test_the_files_of_a_project_are_those_under_its_own_key_only(tmp_path: Path) -> None:
    _put(tmp_path, 'projects/7/derived/crops/a/b.jpg')
    _put(tmp_path, 'projects/70/derived/crops/a/b.jpg')
    _put(tmp_path, 'projects/8/derived/crops/a/b.jpg')
    assert files_of_project(tmp_path, 7) == {'projects/7/derived/crops/a/b.jpg'}
