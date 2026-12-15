"""An export of another project is importable with a bucket store: the import's own scratch folder
holds a download of it for the length of the run, the import records the export's store key, and a
missing export is "export not found", never "format undetected"."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
from fixtures.fake_bucket import FakeBucketClient, files_under, use_bucket_store

from src.clients.storage import scratch as scratch_module
from src.clients.storage.scratch import ScratchSpaceError
from src.schemas.curation.exports import ExportSourceRef
from src.services.curation.dataset_import import paths, runner
from src.services.curation.dataset_import.options import DatasetImportRequest, DatasetSource
from src.services.curation.dataset_import.prepare import PreparedImport
from src.services.curation.dataset_import.scan import detect_format, scan_dataset
from src.services.curation.export_support import ExportNotFoundError
from tests._fake_args import fake_as


OWNER_KEY = 7
OBJECTS = 'projects/7/derived/exports'  # the bucket's object keys
STORE_KEY = f'store/{OBJECTS}'


@pytest.fixture
def bucket(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[FakeBucketClient, Path]:
    client, scratch = use_bucket_store(monkeypatch, tmp_path)
    owners = {'other': SimpleNamespace(status='active', lock_key=OWNER_KEY)}
    monkeypatch.setattr(paths, 'get_project_registry', lambda: SimpleNamespace(get=owners.get))
    return client, scratch


def _put_export(client: FakeBucketClient, *parts: str) -> None:
    base = f'{OBJECTS}/{"/".join(parts)}'
    client.put(f'{base}/manifest.json', b'{}')
    client.put(f'{base}/class_registry.json', b'{"export_id_map": {"1": 0}}')
    client.put(f'{base}/data.yaml', b'names:\n  0: car\n')
    client.put(f'{base}/images/test/a.jpg', b'jpeg')
    client.put(f'{base}/labels/test/a.txt', b'0 0.5 0.5 0.2 0.2\n')


def _source(*parts: str) -> DatasetSource:
    profile, name = (None, parts[0]) if len(parts) == 1 else parts
    return DatasetSource(
        export=ExportSourceRef(project='other', profile_name=profile, export_name=name)
    )


def test_the_store_key_of_an_export_source_is_built_for_a_bucket_only(
    bucket: tuple[FakeBucketClient, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert paths.source_store_key(_source('v1')) == f'{STORE_KEY}/v1'
    assert paths.source_store_key(_source('plates', 'v2')) == f'{STORE_KEY}/plates/v2'
    assert paths.source_store_key(DatasetSource(path='/data/set')) is None
    monkeypatch.setenv('OP_STORAGE_URL', 'file:///data/store')
    assert paths.source_store_key(_source('v1')) is None


def test_the_export_is_downloaded_for_the_block_and_removed_after_it(
    bucket: tuple[FakeBucketClient, Path],
) -> None:
    client, scratch = bucket
    _put_export(client, 'plates', 'v2')

    async def use() -> None:
        async with paths.local_source(_source('plates', 'v2'), owner='import-job1') as folder:
            assert folder == scratch / 'jobs' / 'import-job1'
            assert (folder / 'labels' / 'test' / 'a.txt').is_file()
            assert (folder / 'images' / 'test' / 'a.jpg').is_file()
            assert detect_format(folder) == 'openprocessor_export'

    asyncio.run(use())

    assert files_under(scratch) == []


def test_the_scratch_folder_is_removed_when_the_run_fails(
    bucket: tuple[FakeBucketClient, Path],
) -> None:
    client, scratch = bucket
    _put_export(client, 'v1')

    async def failing_run() -> None:
        async with paths.local_source(_source('v1'), owner='import-job2'):
            assert files_under(scratch)
            raise RuntimeError('chunk failed')

    with pytest.raises(RuntimeError, match='chunk failed'):
        asyncio.run(failing_run())

    assert files_under(scratch) == []


def test_an_export_the_volume_cannot_hold_is_refused_before_the_download(
    bucket: tuple[FakeBucketClient, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    client, scratch = bucket
    _put_export(client, 'v1')
    monkeypatch.setattr(scratch_module.shutil, 'disk_usage', lambda _p: SimpleNamespace(free=10))

    async def use() -> None:
        async with paths.local_source(_source('v1'), owner='import-job3'):
            pytest.fail('the block must not run')

    with pytest.raises(ScratchSpaceError):
        asyncio.run(use())

    assert client.downloads == []
    assert files_under(scratch) == []


def test_a_missing_export_is_export_not_found_and_downloads_nothing(
    bucket: tuple[FakeBucketClient, Path],
) -> None:
    client, scratch = bucket

    async def use() -> None:
        async with paths.local_source(_source('nothing'), owner='import-job4'):
            pytest.fail('the block must not run')

    with pytest.raises(ExportNotFoundError):
        asyncio.run(use())

    assert client.downloads == []
    assert files_under(scratch) == []


def test_a_typed_path_and_a_folder_store_need_no_download(
    bucket: tuple[FakeBucketClient, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def local(source: DatasetSource) -> Path | None:
        async with paths.local_source(source, owner='import-job5') as folder:
            return folder

    assert asyncio.run(local(DatasetSource(path='/data/set'))) is None
    monkeypatch.setenv('OP_STORAGE_URL', 'file:///data/store')
    assert asyncio.run(local(_source('v1'))) is None


def test_the_downloaded_export_is_scanned_not_reported_as_an_undetected_format(
    bucket: tuple[FakeBucketClient, Path],
) -> None:
    client, _scratch = bucket
    _put_export(client, 'v1')
    source = _source('v1')

    async def scan() -> str:
        async with paths.local_source(source, owner='import-job6') as folder:
            found = await scan_dataset(source, path_guard=paths.dataset_path_guard(), local=folder)
            return found.format

    assert asyncio.run(scan()) == 'openprocessor_export'


def test_the_download_folder_is_allowed_and_nothing_beside_it(tmp_path: Path) -> None:
    folder = tmp_path / 'jobs' / 'import-x'
    (folder / 'images').mkdir(parents=True)
    outside = tmp_path / 'jobs' / 'import-y'
    outside.mkdir()
    (folder / 'link').symlink_to(outside)
    guard = paths.allow_under(lambda _p: False, folder)

    assert guard(folder / 'images')
    assert not guard(outside)
    assert not guard(folder / 'link')
    assert not guard(folder / '..' / 'import-y')


def test_the_import_records_the_store_key_of_a_bucket_export(
    bucket: tuple[FakeBucketClient, Path],
) -> None:
    prepared = SimpleNamespace(
        scan=SimpleNamespace(
            entries=[], format='openprocessor_export', root=Path('/gone'), op_export=None
        ),
        source_sha='sha',
        import_key='key',
        reuse_key=None,
    )
    request = SimpleNamespace(source=_source('v1'), options=SimpleNamespace(name='n'))

    document = runner.scan_document(
        fake_as(PreparedImport, prepared),
        fake_as(DatasetImportRequest, request),
        [],
        freeze_test=False,
    )

    assert document['source_root'] == f'{STORE_KEY}/v1'
