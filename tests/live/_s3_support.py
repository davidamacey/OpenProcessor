"""Shared pieces of the live tests that read the harness's throwaway S3 server.

The server is the MinIO of ``docker/test/compose.s3.yml`` (profile ``s3test``); its credentials are
the fixed throwaway values of that disposable overlay, the way ``compose.yml`` fixes the harness's
database secrets. The modules that use this one are named in ``_classes.NEEDS_S3_OVERLAY``: they
are skipped, with the overlay's reason, unless ``VERIFY_COMPOSE_OVERLAYS`` names ``compose.s3.yml``.
"""

from __future__ import annotations

import os
from typing import Any
from urllib.parse import quote

import boto3
from botocore.config import Config

from . import _compose
from ._ingest_support import picture


# docker/test/compose.s3.yml fixes the same values for MinIO and the services that read it.
ACCESS_KEY = 'verify-s3-access'
SECRET_KEY = 'verify-s3-secret'  # nosec B105 - the throwaway credential of the disposable harness


def bucket_client(bucket: str | None = None) -> tuple[Any, str]:
    """A boto3 client on the harness MinIO and ``bucket`` (made when missing); without one, the
    allowed bucket of the source tests."""
    port = os.environ.get('S3TEST_PORT', '5392')
    client = boto3.client(
        's3',
        endpoint_url=f'http://127.0.0.1:{port}',
        region_name='us-east-1',
        aws_access_key_id=ACCESS_KEY,
        aws_secret_access_key=SECRET_KEY,
        config=Config(s3={'addressing_style': 'path'}, connect_timeout=5, read_timeout=30),
    )
    name = bucket or os.environ.get('S3TEST_BUCKET', 'op-s3-test')
    try:
        client.head_bucket(Bucket=name)
    except client.exceptions.ClientError:
        client.create_bucket(Bucket=name)
    return client, name


def put_pictures(
    client: Any, bucket: str, prefix: str, colours: tuple[tuple[int, int, int], ...]
) -> dict[str, str]:
    """Put one picture per colour under ``prefix``; the key to the entity tag MinIO gave it.

    A project stores a photo once by its bytes: each caller owns its colours, so no picture of one
    is a duplicate of another's.
    """
    etags = {}
    for i, colour in enumerate(colours):
        key = f'{prefix}img{i}.jpg'
        put = client.put_object(Bucket=bucket, Key=key, Body=picture(colour))
        etags[key] = put['ETag'].strip('"')
    return etags


def reference(bucket: str, key: str, etag: str) -> str:
    """The stored reference of an object version: ``s3://<bucket>/<key>#etag=<etag>``."""
    return f's3://{bucket}/{quote(key, safe="/")}#etag={quote(etag, safe="")}'


def stored_references(slug: str) -> set[str]:
    """The source identifier of every photo the project ``slug`` holds in the record."""
    out = _compose.psql(
        'SELECT source_identifier FROM photos '
        f"WHERE project_id = (SELECT id FROM projects WHERE slug = '{slug}')"
    )
    return set(out.splitlines())


def keys_under(client: Any, bucket: str, prefix: str) -> set[str]:
    """Every object key of the bucket under ``prefix`` (all pages)."""
    keys: set[str] = set()
    for page in client.get_paginator('list_objects_v2').paginate(Bucket=bucket, Prefix=prefix):
        keys.update(obj['Key'] for obj in page.get('Contents', ()))
    return keys
