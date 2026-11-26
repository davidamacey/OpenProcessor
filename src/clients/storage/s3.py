"""``S3Store``: the ``BlobStore`` protocol over one S3 bucket.

Calls are blocking (boto3); async code reaches them through ``asyncio.to_thread``. One client
serves the whole process (:func:`s3_client_for`); retries and timeouts are the client's
(:mod:`src.clients.s3_client`), not hand-written here.

An S3 object appears whole or not at all and has no rename, so a file a tool writes itself
(ffmpeg) is written to the scratch folder (:meth:`S3Store.reserve_path`) and then uploaded in one
managed transfer (:meth:`S3Store.commit`).
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, BinaryIO

from botocore.exceptions import BotoCoreError, ClientError

from src.clients.s3_client import ObjectGoneError, classify_client_error, make_s3_client
from src.clients.storage.base import BlobStat
from src.clients.storage.local import _segments
from src.clients.storage.scratch import require_inside


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from src.config.storage import S3StoreSettings

# DeleteObjects takes at most 1,000 keys per request.
DELETE_BATCH = 1000
RESERVED_DIR = 'reserved'
# Connections a process may hold open to the bucket at once (managed transfers run threads).
POOL_CONNECTIONS = 32


class NoLocalPathError(RuntimeError):
    """A bucket has no file path: ask ``reserve_path`` (to write) or ``fetch`` (to read)."""


class BucketVersioningError(RuntimeError):
    """The bucket keeps old versions, or its versioning state could not be read."""


class S3Store:
    """Keys are relative to the store root; ``key_prefix`` is the S3 folder the root maps to
    (empty for ``store``: ``projects/...`` is the S3 key ``projects/...``; ``incoming`` for the
    ``incoming`` root)."""

    def __init__(self, client: Any, bucket: str, scratch_root: Path, key_prefix: str = '') -> None:
        self._client = client
        self._bucket = bucket
        self._scratch = scratch_root
        self._prefix = key_prefix.strip('/')

    def _s3_key(self, key: str) -> str:
        parts = _segments(key)
        return '/'.join([self._prefix, *parts] if self._prefix else parts)

    def _relative(self, s3_key: str) -> str:
        return s3_key.removeprefix(f'{self._prefix}/') if self._prefix else s3_key

    def _scratch_path(self, key: str) -> Path:
        return self._scratch.joinpath(RESERVED_DIR, *_segments(key))

    def open_read(self, key: str) -> BinaryIO:
        try:
            body: BinaryIO = self._client.get_object(Bucket=self._bucket, Key=self._s3_key(key))[
                'Body'
            ]
        except ClientError as exc:
            raise self._raise(exc, key) from exc
        return body

    def write_atomic(self, key: str, data: bytes) -> None:
        try:
            self._client.put_object(Bucket=self._bucket, Key=self._s3_key(key), Body=data)
        except ClientError as exc:
            raise classify_client_error(exc) from exc

    def exists(self, key: str) -> bool:
        try:
            self._head(key)
        except FileNotFoundError:
            return False
        return True

    def stat(self, key: str) -> BlobStat:
        head = self._head(key)
        return BlobStat(size=int(head['ContentLength']), mtime=head['LastModified'].timestamp())

    def _head(self, key: str) -> dict[str, Any]:
        try:
            head: dict[str, Any] = self._client.head_object(
                Bucket=self._bucket, Key=self._s3_key(key)
            )
        except ClientError as exc:
            raise self._raise(exc, key) from exc
        return head

    def list_prefix(self, prefix: str) -> list[str]:
        """Whole path segments: ``a/b`` covers ``a/b/c`` and not ``a/bc``; a key that is itself an
        object answers ``[key]``."""
        found = [self._relative(k) for k in self._list(self._s3_key(prefix))]
        if not found and self.exists(prefix):
            return [prefix]
        return sorted(found)

    def delete_prefix(self, prefix: str) -> int:
        """Remove every object under ``prefix`` (and ``prefix`` itself when it is an object), in
        batches of 1,000; return how many."""
        base = self._s3_key(prefix)
        deleted = 0
        for page in self._pages(f'{base}/'):
            deleted += self._delete_batch(page)
        if self.exists(prefix):
            deleted += self._delete_batch([base])
        return deleted

    def _list(self, base: str) -> list[str]:
        return [key for page in self._pages(f'{base}/') for key in page]

    def _pages(self, s3_prefix: str) -> Iterator[list[str]]:
        paginator = self._client.get_paginator('list_objects_v2')
        try:
            for page in paginator.paginate(Bucket=self._bucket, Prefix=s3_prefix):
                yield [item['Key'] for item in page.get('Contents', [])]
        except ClientError as exc:
            raise classify_client_error(exc) from exc

    def _delete_batch(self, keys: list[str]) -> int:
        count = 0
        for start in range(0, len(keys), DELETE_BATCH):
            batch = keys[start : start + DELETE_BATCH]
            try:
                result = self._client.delete_objects(
                    Bucket=self._bucket,
                    Delete={'Objects': [{'Key': k} for k in batch], 'Quiet': True},
                )
            except ClientError as exc:
                raise classify_client_error(exc) from exc
            errors = result.get('Errors') or []
            if errors:
                first = errors[0]
                msg = (
                    f'{len(errors)} of {len(batch)} objects were not deleted '
                    f'({first.get("Code")}: {first.get("Message")})'
                )
                raise OSError(msg)
            count += len(batch)
        return count

    def local_path(self, key: str) -> Path:
        raise NoLocalPathError(
            f'{key!r} is in a bucket and has no local path: use reserve_path to write it '
            'or fetch to read it'
        )

    def reserve_path(self, key: str) -> Path:
        """``<scratch root>/reserved/<key>`` with its folder made; nothing is sent. The same key
        always gives the same path."""
        path = self._scratch_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def commit(self, part_key: str, final_key: str) -> None:
        """Upload the finished file at ``part_key``'s scratch path to ``final_key`` (boto3's managed
        ``upload_file``: multipart above its threshold) and remove the scratch file. A failed
        upload keeps the file and raises. ``part_key == final_key`` publishes a file written under
        its final name."""
        path = self._scratch_path(part_key)
        if not path.is_file():
            raise FileNotFoundError(f'no finished file to commit for {part_key!r}')
        self._client.upload_file(str(path), self._bucket, self._s3_key(final_key))
        path.unlink(missing_ok=True)

    def fetch(self, key: str, dest_file: Path) -> None:
        """Download ``key`` into ``dest_file``, a file under the scratch root (boto3's managed
        ``download_file``)."""
        dest = require_inside(dest_file, self._scratch)
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._client.download_file(self._bucket, self._s3_key(key), str(dest))
        except ClientError as exc:
            raise self._raise(exc, key) from exc

    def check_unversioned(self) -> None:
        """Refuse a bucket that keeps old versions: deleting there only adds a delete marker, so an
        erase would not remove a photo. A server that cannot answer the question is refused too."""
        try:
            status = self._client.get_bucket_versioning(Bucket=self._bucket).get('Status')
        except (ClientError, BotoCoreError) as exc:
            msg = (
                f'the versioning state of bucket {self._bucket!r} could not be read '
                f'({type(exc).__name__}), so the store is refused: an erase must remove a photo'
            )
            raise BucketVersioningError(msg) from exc
        if status:
            msg = (
                f"the store's bucket {self._bucket!r} keeps old versions (status {status}), so an "
                'erase would not remove a photo; use a bucket that never had versioning'
            )
            raise BucketVersioningError(msg)

    @staticmethod
    def _raise(exc: ClientError, key: str) -> Exception:
        error = classify_client_error(exc)
        if isinstance(error, ObjectGoneError):
            return FileNotFoundError(f'no such object: {key!r}')
        return error


_clients: dict[int, tuple[S3StoreSettings, Any]] = {}


def s3_store(settings: S3StoreSettings, key_prefix: str = '') -> S3Store:
    """An :class:`S3Store` on the process's client; ``key_prefix`` is the S3 folder of its root."""
    return S3Store(s3_client_for(settings), settings.bucket, settings.scratch_root, key_prefix)


def s3_client_for(settings: S3StoreSettings) -> Any:
    """The process's client for these settings: built once, rebuilt in a forked child (a boto3
    client's connections are not shared across processes)."""
    pid = os.getpid()
    cached = _clients.get(pid)
    if cached is not None and cached[0] == settings:
        return cached[1]
    client = make_s3_client(
        endpoint_url=settings.endpoint_url,
        region=settings.region,
        # A named endpoint is a self-hosted server (path style); Amazon S3 takes the default.
        path_style=settings.endpoint_url is not None,
        pool=POOL_CONNECTIONS,
        access_key_id=settings.access_key_id,
        secret_access_key=settings.secret_access_key,
    )
    _clients[pid] = (settings, client)
    return client
