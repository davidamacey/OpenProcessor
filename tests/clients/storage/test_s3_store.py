"""The shared S3 client and ``S3Store`` over botocore's ``Stubber`` (no network)."""

from __future__ import annotations

import pytest

from src.clients.s3_client import (
    ObjectFetchError,
    ObjectForbiddenError,
    ObjectGoneError,
    classify_client_error,
    make_s3_client,
)


def _client(**overrides: object) -> object:
    args: dict[str, object] = {
        'endpoint_url': 'http://127.0.0.1:9000',
        'region': 'us-east-1',
        'path_style': True,
        'pool': 4,
        'access_key_id': 'id',
        'secret_access_key': 'secret',
    }
    return make_s3_client(**{**args, **overrides})  # type: ignore[arg-type]


def test_the_client_signs_with_s3v4_for_presigned_posts() -> None:
    client = _client()
    assert client.meta.config.signature_version == 's3v4'  # type: ignore[attr-defined]
    fields = client.generate_presigned_post('bucket', 'incoming/a/b', ExpiresIn=60)  # type: ignore[attr-defined]
    assert fields['fields']['x-amz-algorithm'] == 'AWS4-HMAC-SHA256'


def test_the_client_keeps_the_timeouts_retries_and_addressing_of_source_buckets() -> None:
    config = _client(path_style=True, pool=12).meta.config  # type: ignore[attr-defined]
    assert config.s3['addressing_style'] == 'path'
    assert config.max_pool_connections == 12
    assert (config.connect_timeout, config.read_timeout) == (10, 60)
    assert config.retries['mode'] == 'standard'
    assert _client(path_style=False).meta.config.s3['addressing_style'] == 'auto'  # type: ignore[attr-defined]


def test_half_a_key_pair_is_refused() -> None:
    with pytest.raises(ValueError, match='both an access key id and a secret'):
        _client(secret_access_key=None)


class _BotoError(Exception):
    def __init__(self, code: str, status: int) -> None:
        super().__init__(code)
        self.response = {'Error': {'Code': code}, 'ResponseMetadata': {'HTTPStatusCode': status}}


@pytest.mark.parametrize(
    ('code', 'status', 'kind'),
    [
        ('NoSuchKey', 404, ObjectGoneError),
        ('AccessDenied', 403, ObjectForbiddenError),
        ('SlowDown', 503, ObjectFetchError),
        ('Throttling', 429, ObjectFetchError),
    ],
)
def test_client_errors_map_to_the_three_kinds(code: str, status: int, kind: type) -> None:
    assert type(classify_client_error(_BotoError(code, status))) is kind
