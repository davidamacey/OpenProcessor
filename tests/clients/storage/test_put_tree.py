"""``put_tree``, ``fetch_tree`` and ``list_folders``: a folder moves to and from a bucket whole."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from boto3.exceptions import S3UploadFailedError
from fixtures.fake_bucket import FakeBucketClient, bucket_store

from src.clients.storage.base import ReadOnlyRootError
from src.clients.storage.local import LocalFsStore
from src.clients.storage.roots import RootedStore
from src.clients.storage.s3 import TREE_TRANSFER, TREE_WINDOW, S3Store


if TYPE_CHECKING:
    from pathlib import Path

EXPORT = 'store/projects/7/derived/exports/20261126T100000Z'
PREFIX = 'projects/7/derived/exports/20261126T100000Z'


@pytest.fixture
def scratch(tmp_path: Path) -> Path:
    root = tmp_path / 'scratch'
    root.mkdir()
    return root


def _tree(folder: Path, count: int = 4) -> None:
    for i in range(count):
        path = folder / 'labels' / 'train' / f'{i}.txt'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f'label {i}')
    (folder / 'manifest.json').write_text('{"ok": true}')


def test_put_tree_sends_the_manifest_last_under_the_prefix(tmp_path: Path, scratch: Path) -> None:
    folder = tmp_path / 'build'
    _tree(folder)
    client = FakeBucketClient()
    store = S3Store(client, 'photos', scratch)

    assert store.put_tree(folder, PREFIX, last='manifest.json') == 5

    sent = client.names('upload_file')
    assert sent[-1] == f'{PREFIX}/manifest.json'
    assert sorted(sent[:-1]) == [f'{PREFIX}/labels/train/{i}.txt' for i in range(4)]
    assert client.objects[f'{PREFIX}/labels/train/2.txt'] == b'label 2'
    assert set(client.upload_configs[:-1]) == {TREE_TRANSFER}


def test_a_failed_upload_is_raised_and_the_manifest_is_never_sent(
    tmp_path: Path, scratch: Path
) -> None:
    folder = tmp_path / 'build'
    _tree(folder, count=5)
    client = FakeBucketClient()
    client.fail_uploads = {f'{PREFIX}/labels/train/2.txt'}
    store = S3Store(client, 'photos', scratch)

    with pytest.raises(S3UploadFailedError):
        store.put_tree(folder, PREFIX, last='manifest.json')

    assert f'{PREFIX}/manifest.json' not in client.objects


def test_a_failure_stops_the_files_not_yet_started(tmp_path: Path, scratch: Path) -> None:
    folder = tmp_path / 'build'
    _tree(folder, count=3 * TREE_WINDOW)
    client = FakeBucketClient()
    client.fail_uploads = {f'{PREFIX}/labels/train/0.txt'}
    store = S3Store(client, 'photos', scratch)

    with pytest.raises(S3UploadFailedError):
        store.put_tree(folder, PREFIX, last='manifest.json')

    assert len(client.names('upload_file')) <= TREE_WINDOW


def test_put_tree_refuses_a_last_file_the_folder_does_not_hold(
    tmp_path: Path, scratch: Path
) -> None:
    folder = tmp_path / 'build'
    folder.mkdir()
    (folder / 'a.txt').write_text('a')
    client = FakeBucketClient()
    with pytest.raises(FileNotFoundError, match=r'manifest\.json'):
        S3Store(client, 'photos', scratch).put_tree(folder, PREFIX, last='manifest.json')
    assert client.objects == {}


def test_fetch_tree_brings_back_the_same_bytes_in_the_same_places(
    tmp_path: Path, scratch: Path
) -> None:
    folder = tmp_path / 'build'
    _tree(folder)
    client = FakeBucketClient()
    store = S3Store(client, 'photos', scratch)
    store.put_tree(folder, PREFIX, last='manifest.json')

    dest = scratch / 'jobs' / 'one'
    assert store.fetch_tree(PREFIX, dest) == 5

    for path in folder.rglob('*'):
        if path.is_file():
            assert (dest / path.relative_to(folder)).read_bytes() == path.read_bytes()


def test_fetch_tree_skips_the_named_top_folders(tmp_path: Path, scratch: Path) -> None:
    folder = tmp_path / 'build'
    _tree(folder)
    (folder / 'images' / 'train').mkdir(parents=True)
    (folder / 'images' / 'train' / '0.jpg').write_bytes(b'jpeg')
    (folder / 'labels' / 'images').mkdir()
    (folder / 'labels' / 'images' / 'kept.txt').write_text('not the top-level images folder')
    client = FakeBucketClient()
    store = S3Store(client, 'photos', scratch)
    store.put_tree(folder, PREFIX, last='manifest.json')

    dest = scratch / 'jobs' / 'labels-only'
    assert store.fetch_tree(PREFIX, dest, skip=('images',)) == 6

    assert (dest / 'manifest.json').is_file()
    assert (dest / 'labels' / 'train' / '1.txt').is_file()
    assert (dest / 'labels' / 'images' / 'kept.txt').is_file()
    assert not (dest / 'images').exists()
    assert f'{PREFIX}/images/train/0.jpg' not in client.downloads


def test_tree_size_sums_the_listing_without_reading_an_object(scratch: Path) -> None:
    client = FakeBucketClient()
    client.put(f'{PREFIX}/manifest.json', b'12345')
    client.put(f'{PREFIX}/labels/train/a.txt', b'123')
    client.put(f'{PREFIX}/images/train/a.jpg', b'x' * 100)
    client.put('projects/7/derived/exports/other/manifest.json', b'x' * 999)
    store = S3Store(client, 'photos', scratch)

    assert store.tree_size(PREFIX) == 108
    assert store.tree_size(PREFIX, skip=('images',)) == 8
    assert client.downloads == []
    assert client.names('get_object') == []


def test_fetch_tree_with_everything_skipped_is_not_an_empty_folder(scratch: Path) -> None:
    client = FakeBucketClient()
    client.objects[f'{PREFIX}/images/train/0.jpg'] = b'jpeg'
    store = S3Store(client, 'photos', scratch)
    with pytest.raises(FileNotFoundError, match='no objects'):
        store.fetch_tree(PREFIX, scratch / 'jobs' / 'one', skip=('images',))


def test_fetch_tree_of_a_prefix_with_nothing_is_not_an_empty_folder(scratch: Path) -> None:
    store = S3Store(FakeBucketClient(), 'photos', scratch)
    with pytest.raises(FileNotFoundError, match='no objects'):
        store.fetch_tree(PREFIX, scratch / 'jobs' / 'one')


def test_fetch_tree_refuses_a_destination_outside_the_scratch_root(
    tmp_path: Path, scratch: Path
) -> None:
    client = FakeBucketClient()
    client.objects[f'{PREFIX}/a.txt'] = b'a'
    store = S3Store(client, 'photos', scratch)
    with pytest.raises(ValueError, match='scratch root'):
        store.fetch_tree(PREFIX, tmp_path / 'elsewhere')


def test_fetch_tree_refuses_a_key_that_climbs_out_of_the_folder(scratch: Path) -> None:
    client = FakeBucketClient()
    client.objects[f'{PREFIX}/../escape.txt'] = b'x'
    store = S3Store(client, 'photos', scratch)
    with pytest.raises(ValueError, match='unsafe storage key'):
        store.fetch_tree(PREFIX, scratch / 'jobs' / 'one')
    assert not (scratch / 'jobs' / 'escape.txt').exists()


def test_list_folders_answers_the_immediate_sub_folders_only(scratch: Path) -> None:
    client = FakeBucketClient()
    for key in (
        'projects/7/derived/exports/20260101T000000Z/manifest.json',
        'projects/7/derived/exports/20260101T000000Z/images/train/a.jpg',
        'projects/7/derived/exports/20260102T000000Z/manifest.json',
        'projects/7/derived/exports/current.json',
        'projects/7/derived/exports/single_class/20260103T000000Z/manifest.json',
        'projects/7/derived/exports-other/20260104T000000Z/manifest.json',
    ):
        client.objects[key] = b'x'
    store = S3Store(client, 'photos', scratch)

    assert store.list_folders('projects/7/derived/exports') == [
        '20260101T000000Z',
        '20260102T000000Z',
        'single_class',
    ]
    assert store.list_folders('projects/7/derived/nothing') == []


def test_a_local_store_lists_real_folders_and_not_the_current_link(tmp_path: Path) -> None:
    root = tmp_path / 'exports'
    (root / '20260101T000000Z').mkdir(parents=True)
    (root / '20260102T000000Z').mkdir()
    (root / 'current').symlink_to('20260102T000000Z', target_is_directory=True)
    (root / 'a-file.txt').write_text('x')
    store = LocalFsStore(tmp_path)
    assert store.list_folders('exports') == ['20260101T000000Z', '20260102T000000Z']
    assert store.list_folders('missing') == []


def test_the_rooted_store_applies_the_write_rule_to_a_tree(tmp_path: Path, scratch: Path) -> None:
    folder = tmp_path / 'build'
    _tree(folder)
    rooted, client = bucket_store(scratch)

    rooted.put_tree(folder, EXPORT, last='manifest.json')
    assert f'{PREFIX}/manifest.json' in client.objects
    with pytest.raises(ReadOnlyRootError):
        rooted.put_tree(folder, 'store/projects/7/originals/ab', last='manifest.json')
    assert not any('originals' in key for key in client.objects)

    assert rooted.list_folders('store/projects/7/derived/exports') == ['20261126T100000Z']
    dest = scratch / 'jobs' / 'two'
    assert rooted.fetch_tree(EXPORT, dest) == 5


def test_a_local_root_is_built_in_place_so_a_tree_is_refused(tmp_path: Path) -> None:
    rooted = RootedStore({'projects': tmp_path / 'projects'})
    with pytest.raises(ValueError, match='local root'):
        rooted.put_tree(tmp_path, 'projects/cats/exports', last=None)
    with pytest.raises(ValueError, match='local root'):
        rooted.fetch_tree('projects/cats/exports', tmp_path / 'dest')
