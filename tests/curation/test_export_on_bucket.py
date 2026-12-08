"""An export with the store on a bucket: built in the scratch folder, sent once, removed.

The bucket is an in-memory fake behind the real store classes (``fixtures.fake_bucket``). The
service, the retention and the copy steps are the real ones; ExifTool is a fake that records the
file it was given.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from _export_source_fake import FakeExportSource
from boto3.exceptions import S3UploadFailedError
from fixtures.fake_bucket import FakeBucketClient, use_bucket_store

from curation.test_export_per_image import _manifest_rows, _registry
from src.config import CurationConfig
from src.services.curation import export as export_module, export_images, export_support
from src.services.curation.export import GenericYoloExportService
from src.services.curation.export_support import allocate_export_dir, exports_key


PREFIX = 'projects/1/derived/exports'
ORIGINALS = 'projects/1/originals/ab'
SHA_A, SHA_B = 'a' * 64, 'b' * 64


class _FakeExif:
    """``strip_gps`` copies the file with a marker and notes where the source was and how many
    originals were on the scratch disk at that moment."""

    def __init__(self, scratch: Path) -> None:
        self.sources: list[str] = []
        self.on_disk: list[int] = []
        self._originals = scratch / export_images.ORIGINALS_DIR

    def strip_gps(self, src: str, dest: str) -> None:
        self.sources.append(src)
        self.on_disk.append(sum(1 for p in self._originals.rglob('*') if p.is_file()))
        Path(dest).write_bytes(b'stripped:' + Path(src).read_bytes())


def _doc(image_id: str, image_path: str) -> dict[str, Any]:
    return {
        'crop_id': f'{image_id}-1',
        'image_id': image_id,
        'image_path': image_path,
        'bbox_norm': [0.1, 0.1, 0.5, 0.5],
        'class_id': 1,
        'class_name': 'alpha',
        'class_validated': True,
        'test_holdout': False,
    }


@pytest.fixture
def world(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, photo_front: Any
) -> tuple[FakeBucketClient, Path, _FakeExif]:
    client, scratch = use_bucket_store(monkeypatch, tmp_path)
    client.objects[f'{ORIGINALS}/{SHA_A}'] = b'stored A'
    client.objects[f'{ORIGINALS}/{SHA_B}'] = b'stored B'
    (photo_front.root / 'local.jpg').write_bytes(b'local pixels')
    exif = _FakeExif(scratch)
    monkeypatch.setattr(export_support, 'get_exiftool_client', lambda: exif)
    # the keep-last prune reads its pins from PostgreSQL: it has its own tests
    monkeypatch.setattr(export_module, 'prune_exports_after_write', lambda _config: None)
    return client, scratch, exif


def _service(tmp_path: Path, policy: str = 'drop') -> GenericYoloExportService:
    async def location_policy() -> str:
        return policy

    docs = [
        _doc('aa', f'store/{ORIGINALS}/{SHA_A}'),
        _doc('bb', f'store/{ORIGINALS}/{SHA_B}'),
        _doc('cc', 'source/source_root/local.jpg'),
    ]
    return GenericYoloExportService(
        FakeExportSource(_manifest_rows(docs)),
        config=CurationConfig(export_root=tmp_path / 'unused'),
        registry=_registry(tmp_path / 'reg'),
        location_policy=location_policy,
    )


def _export_name(client: FakeBucketClient) -> str:
    [name] = {key.split('/')[4] for key in client.objects if key.startswith(f'{PREFIX}/2')}
    return name


def _leftovers(scratch: Path) -> list[str]:
    """Every file under the scratch root, and every build or batch folder left in it."""
    folders = [scratch / 'projects' / '1' / 'exports', scratch / export_images.ORIGINALS_DIR]
    found = [p for p in scratch.rglob('*') if p.is_file()]
    found += [child for folder in folders if folder.is_dir() for child in folder.iterdir()]
    return sorted(str(p.relative_to(scratch)) for p in found)


@pytest.mark.asyncio
async def test_an_export_is_built_in_scratch_sent_once_and_the_scratch_is_empty_after(
    world: tuple[FakeBucketClient, Path, _FakeExif], tmp_path: Path
) -> None:
    client, scratch, exif = world

    result = await _service(tmp_path).export_dataset(seed=1)

    name = _export_name(client)
    folder = f'{PREFIX}/{name}'
    assert result.image_count == 3
    # labels, data.yaml and the manifest reached the bucket only through the one tree upload
    assert client.names('put_object') == [f'{PREFIX}/current.json']
    uploaded = client.names('upload_file')
    assert uploaded[-1] == f'{folder}/manifest.json'
    assert f'{folder}/data.yaml' in uploaded
    assert any(key.startswith(f'{folder}/labels/') for key in uploaded)
    assert len([key for key in uploaded if key.startswith(f'{folder}/images/')]) == 3
    # the pointer is the last act: after the manifest
    calls = client.calls
    assert calls.index(('upload_file', f'{folder}/manifest.json')) < calls.index(
        ('put_object', f'{PREFIX}/current.json')
    )
    assert client.objects[f'{PREFIX}/current.json'] == f'{{"target": "{name}"}}'.encode()
    # strip_gps ran on a fetched file under the scratch root, never on a store key
    assert exif.sources
    assert all(src.startswith(str(scratch)) or src.endswith('local.jpg') for src in exif.sources)
    assert sorted(
        client.objects[key] for key in client.objects if key.startswith(f'{folder}/images/')
    ) == [b'stripped:local pixels', b'stripped:stored A', b'stripped:stored B']
    assert _leftovers(scratch) == []


@pytest.mark.asyncio
async def test_stored_originals_download_in_batches_and_a_local_source_is_read_in_place(
    world: tuple[FakeBucketClient, Path, _FakeExif],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, scratch, exif = world

    await _service(tmp_path).export_dataset(seed=1)
    assert sorted(client.names('download_file')) == [f'{ORIGINALS}/{SHA_A}', f'{ORIGINALS}/{SHA_B}']
    assert max(exif.on_disk) == 2  # one batch holds both stored originals
    assert [s for s in exif.sources if s.endswith('local.jpg')]  # read where it lives

    exif.on_disk.clear()
    client.calls.clear()
    monkeypatch.setattr(export_images, 'FETCH_BATCH', 1)
    await _service(tmp_path).export_dataset(seed=1, export_name='second')
    assert len(client.names('download_file')) == 2
    assert max(exif.on_disk) == 1  # the batch folder was removed before the next batch
    assert _leftovers(scratch) == []


@pytest.mark.asyncio
async def test_a_resize_is_the_engines_and_nothing_is_downloaded_for_it(
    world: tuple[FakeBucketClient, Path, _FakeExif],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The engine reads a stored original from the bucket itself: it is handed the key."""
    client, _scratch, _exif = world
    seen: list[Any] = []

    async def fake_cuts(photo: Any, cuts: Any) -> list[str]:
        seen.append(photo)
        return [f'cut-{len(seen)}-{i}' for i in range(len(cuts))]

    monkeypatch.setattr(export_support, 'crop_store_keys', fake_cuts)
    monkeypatch.setattr(export_support, 'derived_bytes', lambda _key: b'resized')

    await _service(tmp_path).export_dataset(seed=1, resize_mode='aspect', image_size=64)

    assert {p.image_id: p.storage_key for p in seen} == {
        'aa': f'store/{ORIGINALS}/{SHA_A}',
        'bb': f'store/{ORIGINALS}/{SHA_B}',
        'cc': None,
    }
    assert client.names('download_file') == []
    assert sum(1 for key in client.objects if '/images/' in key) == 3


@pytest.mark.asyncio
async def test_a_failed_upload_deletes_what_was_sent_leaves_current_alone_and_empties_scratch(
    world: tuple[FakeBucketClient, Path, _FakeExif], tmp_path: Path
) -> None:
    client, scratch, _exif = world
    await _service(tmp_path).export_dataset(seed=1)
    first = _export_name(client)
    before = dict(client.objects)

    client.fail_uploads = {f'{PREFIX}/second/manifest.json'}
    with pytest.raises(S3UploadFailedError):
        await _service(tmp_path).export_dataset(seed=1, export_name='second')

    assert client.objects == before  # nothing of 'second' stays, current still names the first
    assert client.objects[f'{PREFIX}/current.json'] == f'{{"target": "{first}"}}'.encode()
    assert _leftovers(scratch) == []


@pytest.mark.asyncio
async def test_a_failure_while_building_still_removes_the_scratch_folder(
    world: tuple[FakeBucketClient, Path, _FakeExif],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, scratch, _exif = world

    def boom(*_a: Any, **_k: Any) -> str:
        raise RuntimeError('labels failed')

    monkeypatch.setattr(export_module, 'label_content_sha', boom)
    with pytest.raises(RuntimeError, match='labels failed'):
        await _service(tmp_path).export_dataset(seed=1)

    assert client.names('upload_file') == []
    assert _leftovers(scratch) == []


@pytest.mark.asyncio
async def test_a_custom_name_replaces_what_the_bucket_holds_under_it(
    world: tuple[FakeBucketClient, Path, _FakeExif], tmp_path: Path
) -> None:
    client, _scratch, _exif = world
    client.objects[f'{PREFIX}/mine/stale.txt'] = b'from the last export of this name'

    await _service(tmp_path).export_dataset(seed=1, export_name='mine')

    assert f'{PREFIX}/mine/stale.txt' not in client.objects
    assert f'{PREFIX}/mine/manifest.json' in client.objects


def test_an_auto_name_with_objects_in_the_bucket_is_taken(
    world: tuple[FakeBucketClient, Path, _FakeExif],
) -> None:
    client, scratch, _exif = world
    now = datetime(2026, 11, 26, 10, 0, 0, tzinfo=UTC)
    client.objects[f'{PREFIX}/20261126T100000Z/manifest.json'] = b'{}'
    scratch_taken = scratch / 'projects' / '1' / 'exports' / '20261126T100001Z'
    scratch_taken.mkdir(parents=True)

    key = allocate_export_dir(exports_key(), now)

    assert key.endswith('/20261126T100002Z')
    assert (scratch / 'projects' / '1' / 'exports' / '20261126T100002Z').is_dir()


@pytest.mark.asyncio
async def test_a_leftover_scratch_folder_of_a_custom_name_is_not_built_on(
    world: tuple[FakeBucketClient, Path, _FakeExif], tmp_path: Path
) -> None:
    client, scratch, _exif = world
    leftover = scratch / 'projects' / '1' / 'exports' / 'mine' / 'labels' / 'train' / 'old.txt'
    leftover.parent.mkdir(parents=True)
    leftover.write_text('from a crashed run')

    await _service(tmp_path).export_dataset(seed=1, export_name='mine')

    assert not any(key.endswith('old.txt') for key in client.objects)
