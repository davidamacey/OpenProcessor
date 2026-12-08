"""Reading an export as local files with the store on a bucket: ``fetch_export`` and the
``readable_export`` block, and ``resolve_export`` naming an export that lives only in the bucket."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fixtures.fake_bucket import FakeBucketClient, files_under, use_bucket_store

from src.schemas.curation.exports import ExportRef
from src.services.curation.export_fetch import export_name_of, fetch_export, readable_export
from src.services.curation.export_support import ExportNotFoundError, resolve_export


NAME = '20261126T100000Z'
PROFILE_NAME = 'plates/20261126T110000Z'
BASE = 'projects/1/derived/exports'


@pytest.fixture
def bucket(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[FakeBucketClient, Path]:
    client, scratch = use_bucket_store(monkeypatch, tmp_path)
    for name in (NAME, PROFILE_NAME):
        client.put(f'{BASE}/{name}/manifest.json', b'{"dataset_kind": "multi_class"}')
        client.put(f'{BASE}/{name}/data.yaml', b'path: /gone\n')
        client.put(f'{BASE}/{name}/labels/train/a.txt', b'0 0.5 0.5 0.2 0.2\n')
        client.put(f'{BASE}/{name}/images/train/a.jpg', b'jpeg')
    return client, scratch


def test_fetch_export_downloads_the_labels_and_skips_the_pictures_when_asked(
    bucket: tuple[FakeBucketClient, Path],
) -> None:
    client, scratch = bucket
    dest = scratch / 'jobs' / 'one'

    folder = fetch_export(NAME, dest, labels_only=True)

    assert folder == dest
    assert (dest / 'manifest.json').is_file()
    assert (dest / 'labels' / 'train' / 'a.txt').is_file()
    assert not (dest / 'images').exists()
    assert f'{BASE}/{NAME}/images/train/a.jpg' not in client.downloads


def test_fetch_export_takes_the_pictures_too_for_a_whole_download(
    bucket: tuple[FakeBucketClient, Path],
) -> None:
    _client, scratch = bucket
    dest = scratch / 'jobs' / 'two'

    fetch_export(PROFILE_NAME, dest, labels_only=False)

    assert (dest / 'images' / 'train' / 'a.jpg').read_bytes() == b'jpeg'


def test_a_local_store_hands_out_the_export_folder_and_copies_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from _default_record import DEFAULT_RECORD

    monkeypatch.setenv('OP_STORAGE_URL', f'file://{tmp_path}/store')
    monkeypatch.setattr(DEFAULT_RECORD, 'lock_key', 1)
    export = tmp_path / 'store' / 'projects' / '1' / 'derived' / 'exports' / NAME
    export.mkdir(parents=True)
    dest = tmp_path / 'never-made'

    assert fetch_export(NAME, dest, labels_only=True) == export
    assert not dest.exists()


def test_export_name_of_is_the_path_below_the_exports_folder(
    bucket: tuple[FakeBucketClient, Path],
) -> None:
    _client, scratch = bucket
    root = scratch / 'projects' / '1' / 'exports'

    assert export_name_of(root / NAME) == NAME
    assert export_name_of(root / 'plates' / NAME) == f'plates/{NAME}'
    with pytest.raises(ValueError, match='not an export folder'):
        export_name_of(scratch / 'projects' / '2' / 'exports' / NAME)


def test_readable_export_gives_a_local_copy_and_removes_it_on_success_and_failure(
    bucket: tuple[FakeBucketClient, Path],
) -> None:
    _client, scratch = bucket
    logical = str(scratch / 'projects' / '1' / 'exports' / NAME)

    async def read(fail: bool) -> str:
        async with readable_export(logical, owner='check-1', labels_only=True) as folder:
            assert folder is not None
            assert folder != logical
            assert (Path(folder) / 'manifest.json').is_file()
            seen = folder
            if fail:
                raise RuntimeError('check failed')
        return seen

    assert asyncio.run(read(fail=False)).startswith(str(scratch / 'jobs'))
    assert files_under(scratch) == []
    with pytest.raises(RuntimeError, match='check failed'):
        asyncio.run(read(fail=True))
    assert files_under(scratch) == []
    assert not (scratch / 'jobs' / 'check-1').exists()


def test_readable_export_of_nothing_is_nothing(bucket: tuple[FakeBucketClient, Path]) -> None:
    async def read() -> str | None:
        async with readable_export(None, owner='check-2', labels_only=True) as folder:
            return folder

    assert asyncio.run(read()) is None


def test_resolve_export_names_an_export_that_is_only_in_the_bucket(
    bucket: tuple[FakeBucketClient, Path],
) -> None:
    _client, scratch = bucket
    root = scratch / 'projects' / '1' / 'exports'

    assert resolve_export(ExportRef(export_name=NAME)) == root / NAME
    assert (
        resolve_export(ExportRef(profile_name='plates', export_name='20261126T110000Z'))
        == root / 'plates' / '20261126T110000Z'
    )


def test_resolve_export_refuses_a_folder_without_a_manifest_object(
    bucket: tuple[FakeBucketClient, Path],
) -> None:
    client, _scratch = bucket
    client.put(f'{BASE}/half-built/labels/train/a.txt', b'x')

    with pytest.raises(ExportNotFoundError):
        resolve_export(ExportRef(export_name='half-built'))
    with pytest.raises(ExportNotFoundError):
        resolve_export(ExportRef(export_name='missing'))
