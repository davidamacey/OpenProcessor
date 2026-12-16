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
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import batched
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, NamedTuple

from boto3.s3.transfer import TransferConfig
from botocore.exceptions import BotoCoreError, ClientError

from src.clients.s3_client import ObjectGoneError, classify_client_error, make_s3_client
from src.clients.storage.base import BlobStat
from src.clients.storage.local import _segments
from src.clients.storage.scratch import require_inside


if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence

    from src.config.storage import S3StoreSettings

# DeleteObjects takes at most 1,000 keys per request.
DELETE_BATCH = 1000
RESERVED_DIR = 'reserved'
# Connections a process may hold open to the bucket at once (managed transfers run threads).
POOL_CONNECTIONS = 32
# A folder moves 8 files at a time, each file's managed transfer on 4 threads: 8 x 4 = the 32
# connections of the pool (the transfer default is 10 threads, which would overrun it).
TREE_WORKERS = 8
TREE_TRANSFER = TransferConfig(max_concurrency=4)
# Transfers queued at once: a folder of 100,000 files never holds 100,000 pending calls.
TREE_WINDOW = 4 * TREE_WORKERS


class ObjectHead(NamedTuple):
    """What a ``HeadObject`` answers about one object: its size and the user metadata it was stored with."""

    size: int
    metadata: dict[str, str]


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

    def list_keys(self) -> Iterator[str]:
        """Every key under the store root (relative to it), one listing page at a time, so a caller can
        stop at the first key it does not want without paging through the rest of the bucket
        (``ListObjectsV2`` through boto3's paginator,
        https://docs.aws.amazon.com/boto3/latest/guide/paginators.html)."""
        for page in self._pages(f'{self._prefix}/' if self._prefix else ''):
            for key in page:
                yield self._relative(key)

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

    def delete_keys(self, keys: Sequence[str]) -> int:
        """Remove exactly these objects (keys relative to the store root), in batches of 1,000;
        return how many. A key the store refuses to delete raises ``OSError``."""
        return self._delete_batch([self._s3_key(key) for key in keys])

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
        self._upload(path, final_key)
        path.unlink(missing_ok=True)

    def _upload(
        self,
        path: Path,
        key: str,
        config: TransferConfig | None = None,
        extra_args: Mapping[str, Any] | None = None,
    ) -> None:
        """The one upload: boto3's managed ``upload_file`` (multipart above its threshold)."""
        options: dict[str, Any] = {} if config is None else {'Config': config}
        if extra_args:
            options['ExtraArgs'] = dict(extra_args)
        self._client.upload_file(str(path), self._bucket, self._s3_key(key), **options)

    def put_file(self, path: Path, key: str, metadata: Mapping[str, str] | None = None) -> None:
        """Upload the file at ``path`` to ``key`` in one managed transfer, with ``metadata`` stored as the
        object's user metadata (``ExtraArgs['Metadata']``, sent as ``x-amz-meta-*``). The caller's file is
        left in place."""
        extra = {'Metadata': dict(metadata)} if metadata else None
        self._upload(path, key, TREE_TRANSFER, extra)

    def head(self, key: str) -> ObjectHead:
        """The size and user metadata of ``key`` (one ``HeadObject``); ``FileNotFoundError`` when absent.
        S3 gives user-metadata names back in lower case."""
        head = self._head(key)
        return ObjectHead(size=int(head['ContentLength']), metadata=dict(head.get('Metadata', {})))

    def fetch(self, key: str, dest_file: Path) -> None:
        """Download ``key`` into ``dest_file``, a file under the scratch root (boto3's managed
        ``download_file``)."""
        self._download(key, dest_file)

    def _download(self, key: str, dest_file: Path, config: TransferConfig | None = None) -> None:
        dest = require_inside(dest_file, self._scratch)
        dest.parent.mkdir(parents=True, exist_ok=True)
        options = {} if config is None else {'Config': config}
        try:
            self._client.download_file(self._bucket, self._s3_key(key), str(dest), **options)
        except ClientError as exc:
            raise self._raise(exc, key) from exc

    def put_tree(self, local_dir: Path, prefix: str, last: str | None = None) -> int:
        """Upload every file under ``local_dir`` to ``prefix/<relative path>``, at most 8 at once;
        the file named ``last`` (relative to ``local_dir``) goes after all the others, so a reader
        that finds it finds the whole tree. The first failure stops the transfers not yet started
        and is raised, and ``last`` is then not sent. Returns how many files were sent."""
        folder = Path(local_dir)
        files = {
            path.relative_to(folder).as_posix(): path
            for path in folder.rglob('*')
            if path.is_file()
        }
        if last is not None and last not in files:
            raise FileNotFoundError(f'the tree {str(folder)!r} holds no file {last!r} to send last')
        ordered = [name for name in sorted(files) if name != last]
        run_bounded(
            partial(self._upload, files[name], f'{prefix}/{name}', TREE_TRANSFER)
            for name in ordered
        )
        if last is not None:
            self._upload(files[last], f'{prefix}/{last}')
        return len(files)

    def fetch_tree(self, prefix: str, dest_dir: Path, skip: Collection[str] = ()) -> int:
        """Download every object under ``prefix`` into ``dest_dir`` (a folder under the scratch
        root), keeping the relative paths, at most 8 at once; returns how many. The sub-folders
        named in ``skip`` (directly below ``prefix``) are left out. A prefix with nothing to
        download is ``FileNotFoundError``: an empty folder would pass for a real tree."""
        dest = require_inside(dest_dir, self._scratch)
        base = f'{self._s3_key(prefix)}/'
        names = [key.removeprefix(base) for key in self._list(base.removesuffix('/'))]
        names = [
            name
            for name in names
            if not name.endswith('/') and not ('/' in name and name.split('/', 1)[0] in skip)
        ]
        if not names:
            raise FileNotFoundError(f'no objects under {prefix!r}')
        for name in names:
            _segments(name)
        run_bounded(
            partial(
                self._download, f'{prefix}/{name}', dest.joinpath(*name.split('/')), TREE_TRANSFER
            )
            for name in names
        )
        return len(names)

    def tree_size(self, prefix: str, skip: Collection[str] = ()) -> int:
        """The total bytes :meth:`fetch_tree` of ``prefix`` with the same ``skip`` would download,
        summed from the listing (``Size`` of each ``ListObjectsV2`` entry): no object is read."""
        base = f'{self._s3_key(prefix)}/'
        paginator = self._client.get_paginator('list_objects_v2')
        total = 0
        try:
            for page in paginator.paginate(Bucket=self._bucket, Prefix=base):
                for item in page.get('Contents', []):
                    name = item['Key'].removeprefix(base)
                    if name.endswith('/') or ('/' in name and name.split('/', 1)[0] in skip):
                        continue
                    total += int(item['Size'])
        except ClientError as exc:
            raise classify_client_error(exc) from exc
        return total

    def list_folders(self, prefix: str) -> list[str]:
        """The names of the immediate sub-folders of ``prefix`` (S3 ``CommonPrefixes`` of a ``/``
        delimited listing, paged), sorted."""
        base = f'{self._s3_key(prefix)}/'
        paginator = self._client.get_paginator('list_objects_v2')
        names: list[str] = []
        try:
            for page in paginator.paginate(Bucket=self._bucket, Prefix=base, Delimiter='/'):
                names.extend(
                    item['Prefix'].removeprefix(base).rstrip('/')
                    for item in page.get('CommonPrefixes', [])
                )
        except ClientError as exc:
            raise classify_client_error(exc) from exc
        return sorted(names)

    def versioning_status(self) -> str | None:
        """The bucket's versioning ``Status`` (``Enabled`` or ``Suspended``), ``None`` when versioning was never
        set on it: S3 leaves the key out of the answer then (boto3 ``get_bucket_versioning``).

        Raises:
            ClientError | BotoCoreError: the server could not answer (the client's own timeouts apply).
        """
        status: str | None = self._client.get_bucket_versioning(Bucket=self._bucket).get('Status')
        return status

    def check_unversioned(self) -> None:
        """Refuse a bucket that keeps old versions: deleting there only adds a delete marker, so an
        erase would not remove a photo. A server that cannot answer the question is refused too."""
        try:
            status = self.versioning_status()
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


def run_bounded(calls: Iterable[Callable[[], None]]) -> None:
    """Run ``calls`` on at most ``TREE_WORKERS`` threads, ``TREE_WINDOW`` at a time. The first
    failure cancels the calls of its window that have not started and is raised; no later
    window starts."""
    with ThreadPoolExecutor(max_workers=TREE_WORKERS) as pool:
        for window in batched(calls, TREE_WINDOW):
            futures = [pool.submit(call) for call in window]
            try:
                for future in futures:
                    future.result()
            except BaseException:
                for future in futures:
                    future.cancel()
                raise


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
