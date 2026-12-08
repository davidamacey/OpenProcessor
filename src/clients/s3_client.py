"""The one boto3 S3 client factory and the mapping of its failures, shared by every S3 user.

Source buckets (``bulk_ingest/object_store.py``) and the product's own bucket store
(``storage/s3.py``) build their client here, so timeouts, retries and addressing are set once.
boto3 clients are thread-safe: one client serves every thread of a process.
"""

from __future__ import annotations

from typing import Any


ERROR_KIND_GONE = 'gone'
ERROR_KIND_FORBIDDEN = 'forbidden'
ERROR_KIND_FETCH = 'fetch_error'

CONNECT_TIMEOUT_S = 10
READ_TIMEOUT_S = 60
# Botocore's ``max_attempts`` counts retries after the first request (the retries guide).
MAX_RETRIES = 5


class ObjectStoreError(Exception):
    """Base of the classified object-store failures."""

    error_kind = ERROR_KIND_FETCH


class ObjectGoneError(ObjectStoreError):
    error_kind = ERROR_KIND_GONE


class ObjectForbiddenError(ObjectStoreError):
    error_kind = ERROR_KIND_FORBIDDEN


class ObjectFetchError(ObjectStoreError):
    error_kind = ERROR_KIND_FETCH


def make_s3_client(
    *,
    endpoint_url: str | None,
    region: str | None,
    path_style: bool,
    pool: int,
    access_key_id: str | None = None,
    secret_access_key: str | None = None,
) -> Any:
    """A boto3 S3 client with the deployment's timeouts and standard retries.

    ``s3v4`` is fixed because a presigned POST needs it. With no key pair boto3's default
    credential chain finds them (environment, shared file, instance or task role).
    """
    import boto3
    from botocore.config import Config

    if (access_key_id is None) != (secret_access_key is None):
        raise ValueError('an S3 client needs both an access key id and a secret, or neither')
    return boto3.client(
        's3',
        endpoint_url=endpoint_url,
        region_name=region,
        aws_access_key_id=access_key_id,
        aws_secret_access_key=secret_access_key,
        config=Config(
            signature_version='s3v4',
            retries={'mode': 'standard', 'max_attempts': MAX_RETRIES},
            s3={'addressing_style': 'path' if path_style else 'auto'},
            max_pool_connections=pool,
            connect_timeout=CONNECT_TIMEOUT_S,
            read_timeout=READ_TIMEOUT_S,
        ),
    )


def classify_client_error(exc: Exception) -> ObjectStoreError:
    """Map a botocore failure onto the three kinds the pipeline reports."""
    response: dict[str, Any] = getattr(exc, 'response', None) or {}
    code = str(response.get('Error', {}).get('Code', ''))
    status = int(response.get('ResponseMetadata', {}).get('HTTPStatusCode', 0) or 0)
    message = f'{type(exc).__name__}: {exc}'[:300]
    if code in {'NoSuchKey', 'NoSuchVersion', 'NoSuchBucket', '404', 'NotFound'} or status == 404:
        return ObjectGoneError(message)
    if code in {'AccessDenied', '403', 'Forbidden', 'InvalidAccessKeyId', 'SignatureDoesNotMatch'}:
        return ObjectForbiddenError(message)
    if 400 <= status < 500 and status not in {408, 429}:
        return ObjectForbiddenError(message)
    return ObjectFetchError(message)
