"""An in-memory bucket behind the boto3 client calls ``S3Store`` makes (no network).

``FakeBucketClient`` is what ``S3Store`` is given as its client; ``bucket_store`` puts it behind a
``RootedStore`` whose ``store`` root is that bucket, so a test drives the real routing and write rule.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import TYPE_CHECKING, Any

from boto3.exceptions import S3UploadFailedError
from botocore.exceptions import ClientError
from botocore.response import StreamingBody

from src.clients.storage import s3 as s3_module
from src.clients.storage.roots import RootedStore
from src.clients.storage.s3 import S3Store


if TYPE_CHECKING:
    import pytest


def _missing() -> ClientError:
    error = {'Error': {'Code': 'NoSuchKey'}, 'ResponseMetadata': {'HTTPStatusCode': 404}}
    return ClientError(error, 'GetObject')


class _Paginator:
    def __init__(self, client: FakeBucketClient) -> None:
        self._client = client

    def paginate(self, *, Bucket: str, Prefix: str = '', Delimiter: str = '') -> Any:
        keys = sorted(k for k in self._client.objects if k.startswith(Prefix))
        if not Delimiter:
            yield {'Contents': [{'Key': k, 'Size': 1} for k in keys]}
            return
        folders = {
            k[: len(Prefix) + k[len(Prefix) :].index(Delimiter) + 1]
            for k in keys
            if Delimiter in k[len(Prefix) :]
        }
        yield {'CommonPrefixes': [{'Prefix': p} for p in sorted(folders)]}


class FakeBucketClient:
    """Objects by key, every call recorded in ``calls`` as ``(name, key)``; ``fail_uploads`` names
    the keys whose upload raises."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.calls: list[tuple[str, str]] = []
        self.fail_uploads: set[str] = set()
        self.upload_configs: list[Any] = []

    def upload_file(self, filename: str, bucket: str, key: str, **options: Any) -> None:
        self.calls.append(('upload_file', key))
        self.upload_configs.append(options.get('Config'))
        if key in self.fail_uploads:
            raise S3UploadFailedError(f'upload of {key} failed')
        self.objects[key] = Path(filename).read_bytes()

    def download_file(self, bucket: str, key: str, filename: str, **_: Any) -> None:
        self.calls.append(('download_file', key))
        if key not in self.objects:
            raise _missing()
        Path(filename).write_bytes(self.objects[key])

    def put_object(self, *, Bucket: str, Key: str, Body: bytes) -> None:
        self.calls.append(('put_object', Key))
        self.objects[Key] = Body

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        if Key not in self.objects:
            raise _missing()
        data = self.objects[Key]
        return {'Body': StreamingBody(io.BytesIO(data), len(data))}

    def head_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        from datetime import UTC, datetime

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
    monkeypatch.setenv('OP_STORAGE_URL', 's3://photos')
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
    rooted._stores['store'] = S3Store(fake, 'photos', scratch)
    return rooted, fake
