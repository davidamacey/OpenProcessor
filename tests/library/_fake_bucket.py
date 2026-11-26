"""An in-memory bucket for the library tests: the calls ``S3Store`` makes, a rooted store on top of it.

``bucket_store`` gives a real ``RootedStore`` whose ``store`` root is an ``S3Store`` on this client, so the
code under test runs the same routing and write rules as on a bucket; only the network is replaced.
"""

from __future__ import annotations

import io
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from botocore.exceptions import ClientError

from src.clients.storage import s3 as s3_module
from src.clients.storage.roots import RootedStore
from src.config.storage import S3StoreSettings


if TYPE_CHECKING:
    from collections.abc import Iterator

    import pytest

BUCKET = 'photos'


def _gone(operation: str) -> ClientError:
    error = {'Error': {'Code': '404'}, 'ResponseMetadata': {'HTTPStatusCode': 404}}
    return ClientError(error, operation)


class _Paginator:
    def __init__(self, client: FakeBucketClient) -> None:
        self._client = client

    def paginate(
        self, Bucket: str, Prefix: str
    ) -> Iterator[dict[str, Any]]:  # boto3's keyword names
        keys = sorted(k for k in self._client.objects if k.startswith(Prefix))
        yield {'Contents': [{'Key': k} for k in keys]} if keys else {}


class FakeBucketClient:
    """The few boto3 client methods ``S3Store`` uses. ``log`` is every object written, in order."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.log: list[str] = []
        self.downloads: list[str] = []
        self.fail_upload: Exception | None = None
        self.fail_download: Exception | None = None

    def put(self, key: str, data: bytes) -> None:
        """Seed an object (not logged)."""
        self.objects[key] = data

    def upload_file(self, filename: str, bucket: str, key: str, **_: Any) -> None:
        if self.fail_upload is not None:
            raise self.fail_upload
        self.objects[key] = Path(filename).read_bytes()
        self.log.append(key)

    def download_file(self, bucket: str, key: str, filename: str, **_: Any) -> None:
        self.downloads.append(key)
        if self.fail_download is not None:
            raise self.fail_download
        if key not in self.objects:
            raise _gone('HeadObject')
        Path(filename).write_bytes(self.objects[key])

    def put_object(self, Bucket: str, Key: str, Body: bytes) -> None:  # boto3's keyword names
        self.objects[Key] = Body
        self.log.append(Key)

    def head_object(self, Bucket: str, Key: str) -> dict[str, Any]:  # boto3's keyword names
        if Key not in self.objects:
            raise _gone('HeadObject')
        return {'ContentLength': len(self.objects[Key]), 'LastModified': datetime.now(UTC)}

    def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:  # boto3's keyword names
        if Key not in self.objects:
            raise _gone('GetObject')
        return {'Body': io.BytesIO(self.objects[Key])}

    def get_paginator(self, _name: str) -> _Paginator:
        return _Paginator(self)

    def delete_objects(
        self, Bucket: str, Delete: dict[str, Any]
    ) -> dict[str, Any]:  # boto3's keyword names
        for item in Delete['Objects']:
            self.objects.pop(item['Key'], None)
        return {}


def bucket_store(
    monkeypatch: pytest.MonkeyPatch,
    scratch: Path,
    source_roots: dict[str, Path] | None = None,
) -> tuple[RootedStore, FakeBucketClient]:
    """A rooted store whose ``store`` root is the fake bucket, with its scratch folder made and named in
    ``OP_STORAGE_SCRATCH_ROOT`` (what ``scratch_root()`` reads)."""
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
    """Every file below ``folder`` (empty folders do not count: a scratch folder is clean when it holds no file)."""
    return sorted(p for p in folder.rglob('*') if p.is_file())
