"""Python may write and delete four kinds of derived file in the store, nothing else."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from src.clients.storage.base import ReadOnlyRootError
from src.clients.storage.roots import RootedStore
from src.domain.storage_keys import STORE_WRITABLE_KINDS, store_kind_key


KEYS_RS = Path(__file__).parents[3] / 'engine/crates/op_storage/src/keys.rs'
EXPORT = 'store/projects/12/derived/exports/run1'


@pytest.fixture
def rooted(tmp_path: Path) -> RootedStore:
    return RootedStore({'store': tmp_path / 'store'})


@pytest.mark.parametrize('kind', sorted(STORE_WRITABLE_KINDS))
def test_a_write_and_a_delete_work_in_each_writable_kind(rooted: RootedStore, kind: str) -> None:
    key = f'store/projects/12/derived/{kind}/run1/a.json'
    rooted.write_atomic(key, b'{}')
    assert rooted.local_path_for(key, write=True).read_bytes() == b'{}'
    assert rooted.delete_prefix(f'store/projects/12/derived/{kind}/run1') == 1
    assert not rooted.exists(key)


def test_a_prepared_video_folder_is_written_and_deleted(rooted: RootedStore) -> None:
    folder = 'store/projects/12/derived/video/0123456789abcdef0123456789abcdef/remux-7'
    rooted.write_atomic(f'{folder}/remux.mp4', b'mp4')
    assert rooted.local_path_for(f'{folder}/remux.mp4', write=True).read_bytes() == b'mp4'
    assert rooted.delete_prefix(folder) == 1
    assert not rooted.exists(f'{folder}/remux.mp4')


def test_a_part_file_is_reserved_written_by_a_tool_and_committed(rooted: RootedStore) -> None:
    folder = 'store/projects/12/derived/video/0123456789abcdef0123456789abcdef/remux-7'
    part = rooted.reserve_path(f'{folder}/remux.mp4.part')
    assert part.parent.is_dir()
    part.write_bytes(b'mp4')
    rooted.commit(f'{folder}/remux.mp4.part', f'{folder}/remux.mp4')
    assert rooted.open_read(f'{folder}/remux.mp4').read() == b'mp4'
    assert not part.exists()


def test_a_commit_to_a_read_only_key_is_refused_and_leaves_the_part(rooted: RootedStore) -> None:
    part = rooted.reserve_path('store/projects/12/derived/exports/run1/a.part')
    part.write_bytes(b'x')
    with pytest.raises(ReadOnlyRootError):
        rooted.commit(
            'store/projects/12/derived/exports/run1/a.part', 'store/projects/12/originals/a'
        )
    assert part.exists()


@pytest.mark.parametrize(
    'key',
    [
        'store/projects/12/derived/crops/img/a.jpg',
        'store/projects/12/derived/thumbs/a.jpg',
        'store/projects/12/originals/ab/abcdef',
        'store/projects/12/derived/exports',
        'store/projects/12/derived',
        'store/projects/x/derived/exports/run1',
        'store/projects/12/other/exports/run1',
    ],
)
def test_other_store_keys_stay_read_only(rooted: RootedStore, key: str) -> None:
    with pytest.raises(ReadOnlyRootError):
        rooted.write_atomic(key, b'x')
    with pytest.raises(ReadOnlyRootError):
        rooted.delete_prefix(key)
    with pytest.raises(ReadOnlyRootError):
        rooted.local_path_for(key, write=True)
    with pytest.raises(ReadOnlyRootError):
        rooted.reserve_path(key)
    with pytest.raises(ReadOnlyRootError):
        rooted.commit(key, key)


def test_a_read_path_of_a_read_only_key_is_still_handed_out(rooted: RootedStore) -> None:
    assert rooted.local_path_for('store/projects/12/derived/crops/img/a.jpg').name == 'a.jpg'


def test_the_writable_kinds_are_the_engines_four() -> None:
    source = KEYS_RS.read_text()
    names = set(re.findall(r'Self::(?:Exports|Training|Snapshots|Video) => "(\w+)"', source))
    assert names == STORE_WRITABLE_KINDS


def test_store_kind_key_builds_on_the_derived_folder() -> None:
    assert store_kind_key('12', 'exports', 'a') == EXPORT.replace('run1', 'a')
    with pytest.raises(ValueError, match='writable'):
        store_kind_key('12', 'crops')
