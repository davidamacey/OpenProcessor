"""RootedStore routes keys to the physical roots; the source root is read only."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import pytest

from src.clients.storage.base import BlobStore, ReadOnlyRootError
from src.clients.storage.roots import RootNotConfiguredError, build_rooted_store
from src.config import curation_accessors
from src.config.env import EnvError
from src.config.storage import StorageRootPaths, storage_root_paths, store_local_dir


if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def paths(tmp_path: Path) -> StorageRootPaths:
    return StorageRootPaths(
        source_roots={'source_root': tmp_path / 'src'},
        projects=tmp_path / 'proj',
        models=tmp_path / 'models',
        staging=tmp_path / 'staging',
        upgrade=tmp_path / 'upgrade',
        bakeoff_results=tmp_path / 'state' / 'projects',
        pytorch_models=tmp_path / 'pytorch_models',
    )


def test_routes_by_first_segment(paths: StorageRootPaths) -> None:
    store = build_rooted_store(paths)
    assert isinstance(store, BlobStore)
    store.write_atomic('projects/cats/uploads/a.jpg', b'1')
    assert (paths.projects / 'cats' / 'uploads' / 'a.jpg').read_bytes() == b'1'
    assert store.list_prefix('projects/cats') == ['projects/cats/uploads/a.jpg']
    assert store.local_path('projects/cats/uploads/a.jpg') == paths.projects / 'cats/uploads/a.jpg'
    assert store.delete_prefix('projects/cats') == 1


def test_source_root_is_read_only(paths: StorageRootPaths) -> None:
    folder = paths.source_roots['source_root']
    folder.mkdir()
    (folder / 'x.jpg').write_bytes(b'z')
    store = build_rooted_store(paths)
    assert store.exists('source/source_root/x.jpg')
    with pytest.raises(ReadOnlyRootError):
        store.write_atomic('source/source_root/y.jpg', b'1')
    with pytest.raises(ReadOnlyRootError):
        store.delete_prefix('source/source_root/x.jpg')
    assert store.exists('source/source_root/x.jpg')


def test_a_bare_root_is_not_an_object(paths: StorageRootPaths) -> None:
    with pytest.raises(ValueError, match='names a root'):
        build_rooted_store(paths).exists('projects')


def test_paths_come_from_the_existing_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(curation_accessors, '_default_curation_config', None)
    monkeypatch.setenv('OP_PROJECTS_DATA_ROOT', str(tmp_path / 'p'))
    monkeypatch.setenv('OP_TRITON_MODEL_REPO', str(tmp_path / 'm'))
    monkeypatch.setenv('OP_SOURCE_ROOT', str(tmp_path / 's'))
    monkeypatch.setenv('OP_STATE_DIR', str(tmp_path / 'st'))
    got = storage_root_paths()
    assert got.projects == tmp_path / 'p'
    assert got.models == tmp_path / 'm'
    assert got.staging == tmp_path / 'st' / 'staging'
    assert got.source_roots['source_root'] == tmp_path / 's'
    assert got.upgrade == tmp_path / 'st' / 'upgrade'
    assert got.bakeoff_results == tmp_path / 'st' / 'projects'


def test_bakeoff_results_key_resolves_to_the_existing_results_directory(
    paths: StorageRootPaths,
) -> None:
    out = paths.bakeoff_results / 'cats' / 'bakeoff_jobs' / 'out' / 'job1'
    out.mkdir(parents=True)
    (out / 'status.json').write_text('{}')
    store = build_rooted_store(paths)
    assert store.local_path('bakeoff_results/cats/job1') == out
    assert store.exists('bakeoff_results/cats/job1/status.json')


def test_an_uploaded_model_key_resolves_to_the_pytorch_models_mount(
    paths: StorageRootPaths,
) -> None:
    paths.pytorch_models.mkdir()
    (paths.pytorch_models / 'car.pt').write_bytes(b'w')
    store = build_rooted_store(paths)
    assert store.exists('models/pytorch_models/car.pt')
    assert store.local_path('models/pytorch_models/car.pt') == paths.pytorch_models / 'car.pt'
    assert not store.exists('models/pytorch_models/other.pt')


def test_list_prefix_returns_keys_of_the_remapped_roots(paths: StorageRootPaths) -> None:
    out = paths.bakeoff_results / 'cats' / 'bakeoff_jobs' / 'out' / 'job1'
    out.mkdir(parents=True)
    (out / 'status.json').write_text('{}')
    paths.pytorch_models.mkdir()
    (paths.pytorch_models / 'sub').mkdir()
    (paths.pytorch_models / 'sub' / 'car.pt').write_bytes(b'w')
    store = build_rooted_store(paths)
    assert store.list_prefix('bakeoff_results/cats/job1') == [
        'bakeoff_results/cats/job1/status.json'
    ]
    assert store.list_prefix('bakeoff_results/cats') == ['bakeoff_results/cats/job1/status.json']
    assert store.list_prefix('models/pytorch_models/sub') == ['models/pytorch_models/sub/car.pt']


SHA = 'ab' + '0' * 62
ORIGINAL = f'projects/12/originals/ab/{SHA}'


def _store_paths(paths: StorageRootPaths, store: Path) -> StorageRootPaths:
    return dataclasses.replace(paths, store=store)


def test_a_kept_original_is_read_through_the_store_root(
    paths: StorageRootPaths, tmp_path: Path
) -> None:
    store_dir = tmp_path / 'store'
    (store_dir / 'projects/12/originals/ab').mkdir(parents=True)
    (store_dir / ORIGINAL).write_bytes(b'photo')
    rooted = build_rooted_store(_store_paths(paths, store_dir))
    with rooted.open_read(f'store/{ORIGINAL}') as handle:
        assert handle.read() == b'photo'
    assert rooted.local_path(f'store/{ORIGINAL}') == store_dir / ORIGINAL


def test_the_store_root_is_read_only(paths: StorageRootPaths, tmp_path: Path) -> None:
    store_dir = tmp_path / 'store'
    (store_dir / 'projects/12/originals/ab').mkdir(parents=True)
    (store_dir / ORIGINAL).write_bytes(b'photo')
    rooted = build_rooted_store(_store_paths(paths, store_dir))
    with pytest.raises(ReadOnlyRootError):
        rooted.write_atomic(f'store/{ORIGINAL}', b'x')
    with pytest.raises(ReadOnlyRootError):
        rooted.delete_prefix('store/projects/12')
    assert (store_dir / ORIGINAL).read_bytes() == b'photo'


def test_a_store_key_without_a_directory_names_the_setting(paths: StorageRootPaths) -> None:
    assert paths.store is None
    with pytest.raises(RootNotConfiguredError, match='OP_STORAGE_URL'):
        build_rooted_store(paths).exists(f'store/{ORIGINAL}')


def test_the_store_directory_is_the_file_url_of_the_setting(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(curation_accessors, '_default_curation_config', None)
    monkeypatch.setenv('OP_STORAGE_URL', f'file://{tmp_path}/store')
    assert store_local_dir() == tmp_path / 'store'
    assert storage_root_paths().store == tmp_path / 'store'


@pytest.mark.parametrize('url', [None, '', '  ', 's3://a-bucket'])
def test_no_local_store_directory_for_an_unset_or_bucket_setting(
    monkeypatch: pytest.MonkeyPatch, url: str | None
) -> None:
    if url is None:
        monkeypatch.delenv('OP_STORAGE_URL', raising=False)
    else:
        monkeypatch.setenv('OP_STORAGE_URL', url)
    assert store_local_dir() is None


@pytest.mark.parametrize('url', ['/data/store', 'file://relative/dir', 'ftp://host/x', 'http://h'])
def test_any_other_store_setting_is_an_error_naming_it(
    monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    monkeypatch.setenv('OP_STORAGE_URL', url)
    with pytest.raises(EnvError, match='OP_STORAGE_URL'):
        store_local_dir()
