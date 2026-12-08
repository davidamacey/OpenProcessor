"""``RootedStore.delete_upload``: the one write the read-only ``source`` root takes.

A dataset-import copy and a combine copy under the erased project's uploads folder go; a photo read in
place from a source folder, a folder, another project's copy, a ``..`` key and any ``store`` key are
refused or untouched.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from src.clients.storage.roots import RootedStore


if TYPE_CHECKING:
    from pathlib import Path

SLUG = 'cars'


@pytest.fixture
def store(tmp_path: Path) -> RootedStore:
    for rel in (
        'state/cars/uploads/set/a.jpg',
        'state/cars/uploads/combined/vans/b.jpg',
        'state/vans/uploads/c.jpg',
        'photos/d.jpg',
        'store/projects/7/originals/ab/' + 'ab' * 32,
    ):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'x')
    return RootedStore(
        {'projects': tmp_path / 'projects', 'store': tmp_path / 'store'},
        {'project_state': tmp_path / 'state', 'source_root': tmp_path / 'photos'},
    )


def test_a_dataset_copy_and_a_combined_copy_of_the_project_are_removed(
    store: RootedStore, tmp_path: Path
) -> None:
    assert store.delete_upload('source/project_state/cars/uploads/set/a.jpg', SLUG)
    assert store.delete_upload('source/project_state/cars/uploads/combined/vans/b.jpg', SLUG)
    assert not (tmp_path / 'state/cars/uploads/set/a.jpg').exists()
    assert not (tmp_path / 'state/cars/uploads/combined/vans/b.jpg').exists()


def test_a_copy_already_gone_counts_as_done(store: RootedStore) -> None:
    key = 'source/project_state/cars/uploads/set/a.jpg'
    assert store.delete_upload(key, SLUG)
    assert not store.delete_upload(key, SLUG)


@pytest.mark.parametrize(
    'key',
    [
        'source/source_root/d.jpg',
        'source/project_state/vans/uploads/c.jpg',
        'source/project_state/cars/uploads/../../vans/uploads/c.jpg',
        'store/projects/7/originals/ab/' + 'ab' * 32,
        'source/project_state/cars/a.jpg',
    ],
)
def test_anything_but_an_upload_copy_of_the_project_is_refused(
    store: RootedStore, tmp_path: Path, key: str
) -> None:
    with pytest.raises(ValueError, match=r'upload copy|unsafe'):
        store.delete_upload(key, SLUG)
    assert (tmp_path / 'photos/d.jpg').exists()
    assert (tmp_path / 'state/vans/uploads/c.jpg').exists()
    assert (tmp_path / 'store/projects/7/originals/ab' / ('ab' * 32)).exists()


def test_a_folder_is_refused(store: RootedStore, tmp_path: Path) -> None:
    with pytest.raises(IsADirectoryError):
        store.delete_upload('source/project_state/cars/uploads/combined', SLUG)
    assert (tmp_path / 'state/cars/uploads/combined/vans/b.jpg').exists()


def test_a_combined_copy_goes_with_its_copy_project_and_the_source_projects_files_stay(
    store: RootedStore, tmp_path: Path
) -> None:
    # the copy project is "vans": its combined copy of a "cars" photo is its own upload; the file the
    # copy was made from, under "cars", is the source project's and is refused for this slug
    combined = tmp_path / 'state/vans/uploads/combined/cars/a.jpg'
    combined.parent.mkdir(parents=True)
    combined.write_bytes(b'x')
    assert store.delete_upload('source/project_state/vans/uploads/combined/cars/a.jpg', 'vans')
    assert not combined.exists()
    with pytest.raises(ValueError, match='upload copy'):
        store.delete_upload('source/project_state/cars/uploads/set/a.jpg', 'vans')
    assert (tmp_path / 'state/cars/uploads/set/a.jpg').exists()
