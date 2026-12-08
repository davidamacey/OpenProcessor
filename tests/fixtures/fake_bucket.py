"""An in-memory bucket behind the boto3 client calls ``S3Store`` makes (no network).

``FakeBucketClient`` is what ``S3Store`` is given as its client. Two builders put it behind a
``RootedStore`` whose ``store`` root is that bucket, so a test drives the real routing and write rule:
``bucket_store`` (a rooted store over a client you hold) and ``rooted_bucket_store`` (the real
``RootedStore(s3=...)`` construction with the scratch folder in the environment, as a deployment makes it).
"""

from __future__ import annotations

import io
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from boto3.exceptions import S3UploadFailedError
from botocore.exceptions import ClientError
from botocore.response import StreamingBody

from src.clients.storage import s3 as s3_module
from src.clients.storage.roots import RootedStore
from src.clients.storage.s3 import S3Store
from src.config.storage import S3StoreSettings


if TYPE_CHECKING:
    import pytest

BUCKET = 'photos'


def _missing() -> ClientError:
    error = {'Error': {'Code': 'NoSuchKey'}, 'ResponseMetadata': {'HTTPStatusCode': 404}}
    return ClientError(error, 'GetObject')


class _Paginator:
    def __init__(self, client: FakeBucketClient) -> None:
        self._client = client

    def paginate(self, *, Bucket: str, Prefix: str = '', Delimiter: str = '') -> Any:
        keys = sorted(k for k in self._client.objects if k.startswith(Prefix))
        if not Delimiter:
            yield {'Contents': [{'Key': k, 'Size': len(self._client.objects[k])} for k in keys]}
            return
        folders = {
            k[: len(Prefix) + k[len(Prefix) :].index(Delimiter) + 1]
            for k in keys
            if Delimiter in k[len(Prefix) :]
        }
        yield {'CommonPrefixes': [{'Prefix': p} for p in sorted(folders)]}


class FakeBucketClient:
    """Objects by key. Every call is recorded in ``calls`` as ``(name, key)``; ``log`` is the key of
    each object written by a call (not by ``put``), in order; ``downloads`` the keys downloaded.

    ``fail_uploads`` names the keys whose upload raises; ``fail_upload`` / ``fail_download`` make every
    upload / download raise that exception.
    """

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.calls: list[tuple[str, str]] = []
        self.log: list[str] = []
        self.downloads: list[str] = []
        self.fail_uploads: set[str] = set()
        self.fail_upload: Exception | None = None
        self.fail_download: Exception | None = None
        self.upload_configs: list[Any] = []

    def put(self, key: str, data: bytes) -> None:
        """Seed an object (not recorded)."""
        self.objects[key] = data

    def upload_file(self, filename: str, bucket: str, key: str, **options: Any) -> None:
        self.calls.append(('upload_file', key))
        self.upload_configs.append(options.get('Config'))
        if self.fail_upload is not None:
            raise self.fail_upload
        if key in self.fail_uploads:
            raise S3UploadFailedError(f'upload of {key} failed')
        self.objects[key] = Path(filename).read_bytes()
        self.log.append(key)

    def download_file(self, bucket: str, key: str, filename: str, **_: Any) -> None:
        self.calls.append(('download_file', key))
        self.downloads.append(key)
        if self.fail_download is not None:
            raise self.fail_download
        if key not in self.objects:
            raise _missing()
        Path(filename).write_bytes(self.objects[key])

    def put_object(self, *, Bucket: str, Key: str, Body: bytes) -> None:
        self.calls.append(('put_object', Key))
        self.objects[Key] = Body
        self.log.append(Key)

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        if Key not in self.objects:
            raise _missing()
        data = self.objects[Key]
        return {'Body': StreamingBody(io.BytesIO(data), len(data))}

    def head_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        if Key not in self.objects:
            raise _missing()
        return {'ContentLength': len(self.objects[Key]), 'LastModified': datetime.now(UTC)}

    def delete_objects(self, *, Bucket: str, Delete: dict[str, Any]) -> dict[str, Any]:
        for item in Delete['Objects']:
            self.calls.append(('delete', item['Key']))
            self.objects.pop(item['Key'], None)
        return {}

    def get_paginator(self, name: str) -> _Paginator:
        assert name == 'list_objects_v2'
        return _Paginator(self)

    def names(self, call: str) -> list[str]:
        """The keys of the recorded calls named ``call``, in call order."""
        return [key for name, key in self.calls if name == call]


def use_bucket_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[FakeBucketClient, Path]:
    """Make the deployment's store a bucket for this test: ``OP_STORAGE_URL=s3://photos``, a scratch
    folder, the real ``build_rooted_store`` over the returned fake client, and the bound project
    with the key 1. Returns the client and the scratch folder."""
    from _default_record import DEFAULT_RECORD

    scratch = tmp_path / 'scratch'
    scratch.mkdir(exist_ok=True)
    client = FakeBucketClient()
    monkeypatch.setenv('OP_STORAGE_URL', f's3://{BUCKET}')
    monkeypatch.setenv('OP_STORAGE_SCRATCH_ROOT', str(scratch))
    monkeypatch.setattr(s3_module, 's3_client_for', lambda _settings: client)
    monkeypatch.setattr(DEFAULT_RECORD, 'lock_key', 1)
    return client, scratch


def bucket_store(
    scratch: Path, client: FakeBucketClient | None = None
) -> tuple[RootedStore, FakeBucketClient]:
    """A ``RootedStore`` whose ``store`` root is ``client``'s bucket (scratch folder ``scratch``)."""
    fake = client or FakeBucketClient()
    rooted = RootedStore({})
    rooted._stores['store'] = S3Store(fake, BUCKET, scratch)
    return rooted, fake


def rooted_bucket_store(
    monkeypatch: pytest.MonkeyPatch,
    scratch: Path,
    source_roots: dict[str, Path] | None = None,
) -> tuple[RootedStore, FakeBucketClient]:
    """A rooted store built from bucket settings (its ``store`` and ``incoming`` roots are the fake
    bucket), with the scratch folder made and named in ``OP_STORAGE_SCRATCH_ROOT``."""
    scratch.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv('OP_STORAGE_SCRATCH_ROOT', str(scratch))
    client = FakeBucketClient()
    monkeypatch.setattr(s3_module, 's3_client_for', lambda _settings: client)
    settings = S3StoreSettings(
        bucket=BUCKET,
        endpoint_url=None,
        region='us-east-1',
        access_key_id=None,
        secret_access_key=None,
        scratch_root=scratch,
    )
    return RootedStore({}, source_roots, s3=settings), client


def files_under(folder: Path) -> list[Path]:
    """Every file below ``folder`` (empty folders do not count: a scratch folder is clean when it holds
    no file)."""
    return sorted(p for p in folder.rglob('*') if p.is_file())
