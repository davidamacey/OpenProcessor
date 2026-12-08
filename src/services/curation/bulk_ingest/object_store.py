"""The object-store seam of S3 ingest: references, configuration and the client.

Everything that talks to S3 or an S3-compatible store goes through
:class:`ObjectStore`, so tests run against an in-memory fake and the one real
implementation, :class:`Boto3ObjectStore`, is only built when a route or the
dispatcher first needs it.

Credentials are never handled here: boto3's default chain finds them (environment,
a mounted shared-credentials file, or an instance or task role). Which buckets and
prefixes may be read is deployment configuration (``OP_S3_ALLOWED``); an empty list
means S3 is off and every S3 operation is refused (fail closed).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol
from urllib.parse import parse_qs, quote, unquote

from src.clients.s3_client import (
    ObjectFetchError,
    ObjectForbiddenError,
    ObjectGoneError,
    ObjectStoreError,
    classify_client_error,
    make_s3_client,
)
from src.config.env import env_bool, env_int, env_str
from src.config.storage import store_bucket


if TYPE_CHECKING:
    from datetime import datetime

# The failure classes live in ``src.clients.s3_client`` (the shared client); this module's callers
# keep importing them from here.
__all__ = [
    'Boto3ObjectStore',
    'ListPage',
    'ListedObject',
    'ObjectFetchError',
    'ObjectForbiddenError',
    'ObjectGoneError',
    'ObjectRef',
    'ObjectStore',
    'ObjectStoreError',
    'S3Config',
    'S3NotAllowedError',
    'S3NotConfiguredError',
    'StoreBucketRefusedError',
    'get_object_store',
]

DEFAULT_LIST_WORKERS = 8
LIST_PAGE_SIZE = 1000


class S3NotConfiguredError(Exception):
    """``OP_S3_ALLOWED`` is empty: S3 is off."""


class S3NotAllowedError(Exception):
    """The bucket or prefix is outside ``OP_S3_ALLOWED``."""


class StoreBucketRefusedError(S3NotAllowedError):
    """The bucket is the store's own (``OP_STORAGE_URL``): never a source, whatever
    ``OP_S3_ALLOWED`` lists."""


@dataclass(frozen=True)
class ObjectRef:
    """One object version: the unit the queue, the fetch and the stored image
    reference are all made of."""

    bucket: str
    key: str
    etag: str = ''
    version_id: str | None = None
    size: int | None = None

    def to_uri(self) -> str:
        """``s3://bucket/key#etag=...[&version=...]`` with the key percent-encoded,
        the value stored as the image's ``source_identifier``."""
        frag = f'etag={quote(self.etag, safe="")}'
        if self.version_id:
            frag += f'&version={quote(self.version_id, safe="")}'
        return f's3://{self.bucket}/{quote(self.key, safe="/")}#{frag}'

    @classmethod
    def parse(cls, uri: str) -> ObjectRef:
        if not uri.startswith('s3://'):
            raise ValueError(f'not an s3 reference: {uri[:80]!r}')
        rest = uri[len('s3://') :]
        location, _, fragment = rest.partition('#')
        bucket, _, quoted_key = location.partition('/')
        if not bucket or not quoted_key:
            raise ValueError(f'no bucket or key in {uri[:80]!r}')
        query = parse_qs(fragment, keep_blank_values=True)
        return cls(
            bucket=bucket,
            key=unquote(quoted_key),
            etag=(query.get('etag') or [''])[0],
            version_id=query['version'][0] if query.get('version') else None,
        )


@dataclass(frozen=True)
class ListedObject:
    ref: ObjectRef
    last_modified: datetime


@dataclass(frozen=True)
class ListPage:
    objects: list[ListedObject]
    prefixes: list[str]
    next_token: str | None


class ObjectStore(Protocol):
    """Blocking calls; callers run them in a thread."""

    def list_page(
        self, bucket: str, prefix: str, *, token: str | None, delimiter: str | None
    ) -> ListPage: ...

    def presign(self, ref: ObjectRef, expires_in: int) -> str: ...


@dataclass(frozen=True)
class S3Config:
    allowed: tuple[tuple[str, str], ...] = ()
    endpoint_url: str | None = None
    region: str | None = None
    path_style: bool = False
    list_workers: int = DEFAULT_LIST_WORKERS
    # The bucket of an ``s3://`` store. It holds every project's originals and pending direct
    # uploads, so it is refused whole even when an operator lists it.
    store_bucket: str | None = None

    @property
    def configured(self) -> bool:
        return bool(self.allowed)

    def check(self, bucket: str, key_or_prefix: str = '') -> None:
        """Raise unless ``bucket`` and the key or prefix lie inside the allow-list and ``bucket``
        is not the store's own (:class:`StoreBucketRefusedError`)."""
        if not self.configured:
            raise S3NotConfiguredError(
                'S3 is not configured: set OP_S3_ALLOWED to bucket[/prefix] entries'
            )
        if bucket == self.store_bucket:
            raise StoreBucketRefusedError(
                f"s3://{bucket} is the store's own bucket: it holds every project's photos and "
                'pending uploads, so it is never read as a source'
            )
        for allowed_bucket, allowed_prefix in self.allowed:
            if bucket == allowed_bucket and key_or_prefix.startswith(allowed_prefix):
                return
        raise S3NotAllowedError(f's3://{bucket}/{key_or_prefix} is outside OP_S3_ALLOWED')

    @classmethod
    def from_env(cls) -> S3Config:
        entries: list[tuple[str, str]] = []
        for item in env_str('OP_S3_ALLOWED', '').split(','):
            text = item.strip().removeprefix('s3://')
            if not text:
                continue
            bucket, _, prefix = text.partition('/')
            entries.append((bucket, prefix.lstrip('/')))
        return cls(
            allowed=tuple(entries),
            endpoint_url=env_str('OP_S3_ENDPOINT_URL') or None,
            region=env_str('OP_S3_REGION') or None,
            path_style=env_bool('OP_S3_PATH_STYLE'),
            list_workers=env_int('OP_S3_LIST_WORKERS', DEFAULT_LIST_WORKERS, minimum=1),
            store_bucket=store_bucket(),
        )


def _strip_etag(value: Any) -> str:
    return str(value or '').strip('"')


class Boto3ObjectStore:
    """The production :class:`ObjectStore`. boto3 clients are thread-safe, so one
    client serves every thread of the process."""

    def __init__(self, config: S3Config) -> None:
        self._client = make_s3_client(
            endpoint_url=config.endpoint_url,
            region=config.region,
            path_style=config.path_style,
            pool=config.list_workers + 4,
        )

    def list_page(
        self, bucket: str, prefix: str, *, token: str | None, delimiter: str | None
    ) -> ListPage:
        params: dict[str, Any] = {'Bucket': bucket, 'Prefix': prefix, 'MaxKeys': LIST_PAGE_SIZE}
        if token:
            params['ContinuationToken'] = token
        if delimiter:
            params['Delimiter'] = delimiter
        try:
            resp = self._client.list_objects_v2(**params)
        except Exception as exc:
            raise classify_client_error(exc) from exc
        objects = [
            ListedObject(
                ObjectRef(
                    bucket, item['Key'], _strip_etag(item.get('ETag')), None, item.get('Size')
                ),
                item['LastModified'],
            )
            for item in resp.get('Contents', [])
        ]
        prefixes = [p['Prefix'] for p in resp.get('CommonPrefixes', [])]
        return ListPage(objects, prefixes, resp.get('NextContinuationToken'))

    def presign(self, ref: ObjectRef, expires_in: int) -> str:
        params: dict[str, Any] = {'Bucket': ref.bucket, 'Key': ref.key}
        if ref.version_id:
            params['VersionId'] = ref.version_id
        url: str = self._client.generate_presigned_url(
            'get_object', Params=params, ExpiresIn=expires_in
        )
        return url


_stores: dict[int, Boto3ObjectStore] = {}


def get_object_store() -> ObjectStore:
    """The process's store (one per process id, so a forked worker builds its own).
    Raises :class:`S3NotConfiguredError` while S3 is off."""
    config = S3Config.from_env()
    if not config.configured:
        raise S3NotConfiguredError(
            'S3 is not configured: set OP_S3_ALLOWED to bucket[/prefix] entries'
        )
    pid = os.getpid()
    if pid not in _stores:
        _stores[pid] = Boto3ObjectStore(config)
    return _stores[pid]
