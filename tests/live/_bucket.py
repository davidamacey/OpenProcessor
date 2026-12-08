"""Shared pieces of the live bucket-store test: the product's store on the bucket ``op-store-test`` of
the throwaway S3 server (``docker/test/compose.s3.yml``, service ``minio``), with the store
services pointed at it by ``docker/test/compose.store-s3.yml``.

The client and the key listing are the ones of ``_s3_support``; this module adds the store bucket,
the project's key prefix and the check that the stack carries both overlays.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

from . import _compose
from ._s3_support import bucket_client
from .conftest import compose_overlay_names


if TYPE_CHECKING:
    from collections.abc import Mapping

STORE_BUCKET = 'op-store-test'
OVERLAYS = ('compose.s3.yml', 'compose.store-s3.yml')
OVERLAYS_MISSING = (
    'needs both S3 overlays: VERIFY_COMPOSE_OVERLAYS must name compose.s3.yml and '
    'compose.store-s3.yml, so the stack keeps its store in the bucket '
    '(docker/test/README.md, "The S3 overlay")'
)


def overlays_named(env: Mapping[str, str] | None = None) -> bool:
    """Whether the stack under test was started with the throwaway server and the bucket store."""
    named = compose_overlay_names(os.environ if env is None else env)
    return all(name in named for name in OVERLAYS)


def store_client() -> Any:
    """A boto3 client on the harness S3 server; the store bucket is made when it is missing."""
    client, _ = bucket_client(STORE_BUCKET)
    return client


def project_prefix(slug: str) -> str:
    """``projects/<key>/``: where the store keeps the project, the key being ``projects.lock_key``
    (no route serves it; ``_record.exports_dir`` reads it the same way for a folder store)."""
    quoted = slug.replace("'", "''")
    key = int(_compose.psql(f"SELECT lock_key FROM projects WHERE slug = '{quoted}'"))  # nosec B608
    return f'projects/{key}/'


def object_bytes(client: Any, key: str) -> bytes:
    """The body of one object of the store bucket."""
    body: bytes = client.get_object(Bucket=STORE_BUCKET, Key=key)['Body'].read()
    return body
