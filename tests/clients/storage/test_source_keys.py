"""``source/<root name>/<relative path>`` and ``store/...`` keys reach their folders, read only."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from src.clients.storage.base import ReadOnlyRootError
from src.clients.storage.roots import RootedStore, RootNotConfiguredError, build_rooted_store
from src.config.curation import CurationConfig
from src.config.storage import PROJECT_STATE_ROOT, StorageRootPaths, source_root_folders


if TYPE_CHECKING:
    from pathlib import Path

SHA = 'cd' + '1' * 62
COPY_KEY = 'source/project_state/cats/uploads/datasets/ab12/x.jpg'
ALIAS_KEY = 'source/archive/a.jpg'
ORIGINAL_KEY = f'store/projects/12/originals/cd/{SHA}'


@pytest.fixture
def paths(tmp_path: Path) -> StorageRootPaths:
    def sub(name: str) -> Path:
        return tmp_path / name

    sub('archive').mkdir()
    (sub('archive') / 'a.jpg').write_bytes(b'alias')
    (sub('archive') / 'sub').mkdir()
    (sub('archive') / 'sub' / 'b.jpg').write_bytes(b'b')
    copy = sub('state') / 'projects' / 'cats' / 'uploads' / 'datasets' / 'ab12'
    copy.mkdir(parents=True)
    (copy / 'x.jpg').write_bytes(b'copy')
    kept = sub('store') / 'projects' / '12' / 'originals' / 'cd'
    kept.mkdir(parents=True)
    (kept / SHA).write_bytes(b'kept')
    return StorageRootPaths(
        source_roots={'archive': sub('archive'), PROJECT_STATE_ROOT: sub('state') / 'projects'},
        projects=sub('proj'),
        models=sub('models'),
        staging=sub('staging'),
        upgrade=sub('upgrade'),
        bakeoff_results=sub('state') / 'projects',
        pytorch_models=sub('pytorch_models'),
        store=sub('store'),
    )


def test_each_key_reaches_its_folder(paths: StorageRootPaths) -> None:
    store = build_rooted_store(paths)
    for key, body in ((ALIAS_KEY, b'alias'), (COPY_KEY, b'copy'), (ORIGINAL_KEY, b'kept')):
        assert store.exists(key)
        with store.open_read(key) as handle:
            assert handle.read() == body
        assert store.stat(key).size == len(body)
    assert store.list_prefix('source/archive/sub') == ['source/archive/sub/b.jpg']


def test_every_write_and_delete_is_refused(paths: StorageRootPaths) -> None:
    store = build_rooted_store(paths)
    for key in (ALIAS_KEY, COPY_KEY, ORIGINAL_KEY):
        with pytest.raises(ReadOnlyRootError):
            store.write_atomic(key, b'x')
        with pytest.raises(ReadOnlyRootError):
            store.delete_prefix(key)
        assert store.exists(key)


def test_local_path_for_hands_out_the_folder_path(paths: StorageRootPaths) -> None:
    assert paths.store is not None
    store = build_rooted_store(paths)
    assert store.local_path_for(ALIAS_KEY) == paths.source_roots['archive'] / 'a.jpg'
    assert store.local_path_for(ORIGINAL_KEY) == paths.store / ORIGINAL_KEY.removeprefix('store/')
    for key in (ALIAS_KEY, ORIGINAL_KEY):
        with pytest.raises(ReadOnlyRootError):
            store.local_path_for(key, write=True)


def test_an_unknown_root_name_or_a_bare_root_name_is_refused(paths: StorageRootPaths) -> None:
    store = build_rooted_store(paths)
    with pytest.raises(RootNotConfiguredError, match='nowhere'):
        store.exists('source/nowhere/a.jpg')
    with pytest.raises(ValueError, match='names a source root'):
        store.exists('source/archive')
    assert isinstance(store, RootedStore)


def test_the_folders_come_from_the_settings(tmp_path: Path) -> None:
    cfg = CurationConfig(
        source_root=tmp_path / 'main',
        source_path_aliases={'archive': tmp_path / 'arch'},
        state_dir=tmp_path / 'state',
    )
    assert source_root_folders(cfg) == {
        'archive': tmp_path / 'arch',
        'source_root': tmp_path / 'main',
        'project_state': tmp_path / 'state' / 'projects',
    }
