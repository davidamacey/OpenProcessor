"""``S3Store`` files for tools: ``reserve_path``, ``commit``, ``fetch`` and the scratch folder rules."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from boto3.exceptions import S3UploadFailedError
from botocore.exceptions import ClientError

from src.clients.storage.s3 import NoLocalPathError, S3Store
from src.clients.storage.scratch import remove_inside


KEY = 'projects/7/derived/video/ab/clip.mp4'
PART = 'projects/7/derived/video/ab/clip.mp4.part'


class _TransferClient:
    """The two managed transfers boto3 puts on a client, recorded and failable."""

    def __init__(self, *, fail_upload: bool = False) -> None:
        self.uploads: list[tuple[bytes, str, str]] = []
        self.objects: dict[str, bytes] = {}
        self.fail_upload = fail_upload
        self.downloads: list[str] = []

    def upload_file(self, filename: str, bucket: str, key: str, **_: Any) -> None:
        if self.fail_upload:
            raise S3UploadFailedError('upload failed')
        self.uploads.append((Path(filename).read_bytes(), bucket, key))

    def download_file(self, bucket: str, key: str, filename: str, **_: Any) -> None:
        self.downloads.append(key)
        if key not in self.objects:
            error = {'Error': {'Code': '404'}, 'ResponseMetadata': {'HTTPStatusCode': 404}}
            raise ClientError(error, 'HeadObject')
        Path(filename).write_bytes(self.objects[key])


@pytest.fixture
def scratch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / 'scratch'
    root.mkdir()
    monkeypatch.setenv('OP_STORAGE_SCRATCH_ROOT', str(root))
    return root


def _store(client: _TransferClient, scratch: Path, prefix: str = '') -> S3Store:
    return S3Store(client, 'photos', scratch, prefix)


def test_reserve_path_is_the_same_scratch_path_and_sends_nothing(scratch: Path) -> None:
    client = _TransferClient()
    store = _store(client, scratch)
    first = store.reserve_path(KEY)
    assert first == scratch / 'reserved' / KEY
    assert first.parent.is_dir()
    assert not first.exists()
    assert store.reserve_path(KEY) == first
    assert client.uploads == []


def test_commit_uploads_the_part_file_to_the_final_key_and_removes_it(scratch: Path) -> None:
    client = _TransferClient()
    store = _store(client, scratch)
    store.reserve_path(PART).write_bytes(b'video bytes')
    store.commit(PART, KEY)
    assert client.uploads == [(b'video bytes', 'photos', KEY)]
    assert not (scratch / 'reserved' / PART).exists()


def test_commit_of_a_key_onto_itself_publishes_the_file(scratch: Path) -> None:
    client = _TransferClient()
    store = _store(client, scratch)
    store.reserve_path(KEY).write_bytes(b'x')
    store.commit(KEY, KEY)
    assert client.uploads == [(b'x', 'photos', KEY)]
    assert not (scratch / 'reserved' / KEY).exists()


def test_a_failed_upload_keeps_the_file_and_raises(scratch: Path) -> None:
    client = _TransferClient(fail_upload=True)
    store = _store(client, scratch)
    path = store.reserve_path(PART)
    path.write_bytes(b'precious')
    with pytest.raises(S3UploadFailedError):
        store.commit(PART, KEY)
    assert path.read_bytes() == b'precious'


def test_commit_without_a_finished_file_is_refused(scratch: Path) -> None:
    client = _TransferClient()
    with pytest.raises(FileNotFoundError, match='no finished file'):
        _store(client, scratch).commit(PART, KEY)
    assert client.uploads == []


def test_fetch_downloads_into_a_file_under_the_scratch_root(scratch: Path) -> None:
    client = _TransferClient()
    client.objects[KEY] = b'stored'
    dest = scratch / 'fetched' / 'clip.mp4'
    _store(client, scratch).fetch(KEY, dest)
    assert dest.read_bytes() == b'stored'


def test_fetch_of_a_missing_key_is_file_not_found(scratch: Path) -> None:
    with pytest.raises(FileNotFoundError):
        _store(_TransferClient(), scratch).fetch(KEY, scratch / 'x')


def test_fetch_outside_the_scratch_root_is_refused(scratch: Path, tmp_path: Path) -> None:
    client = _TransferClient()
    client.objects[KEY] = b'stored'
    with pytest.raises(ValueError, match='not inside the scratch root'):
        _store(client, scratch).fetch(KEY, tmp_path / 'elsewhere.mp4')
    assert client.downloads == []


def test_a_bucket_has_no_local_path(scratch: Path) -> None:
    with pytest.raises(NoLocalPathError, match='reserve_path'):
        _store(_TransferClient(), scratch).local_path(KEY)


def test_remove_inside_deletes_a_scratch_file_and_folder(scratch: Path) -> None:
    (scratch / 'a').mkdir()
    (scratch / 'a' / 'f').write_bytes(b'1')
    remove_inside(scratch / 'a' / 'f')
    assert not (scratch / 'a' / 'f').exists()
    remove_inside(scratch / 'a')
    assert not (scratch / 'a').exists()
    remove_inside(scratch / 'a')


def test_remove_inside_refuses_a_path_outside_or_the_root_itself(
    scratch: Path, tmp_path: Path
) -> None:
    outside = tmp_path / 'keep.bin'
    outside.write_bytes(b'keep')
    with pytest.raises(ValueError, match='not inside the scratch root'):
        remove_inside(outside)
    with pytest.raises(ValueError, match='not inside the scratch root'):
        remove_inside(scratch / '..' / 'keep.bin')
    with pytest.raises(ValueError, match='not inside the scratch root'):
        remove_inside(scratch)
    assert outside.exists()
    assert scratch.exists()
