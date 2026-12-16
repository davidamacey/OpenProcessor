"""The shared S3 client and ``S3Store`` over botocore's ``Stubber`` (no network)."""

from __future__ import annotations

import io
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from botocore.response import StreamingBody
from botocore.stub import ANY, Stubber

from src.clients.s3_client import (
    ObjectFetchError,
    ObjectForbiddenError,
    ObjectGoneError,
    classify_client_error,
    make_s3_client,
)
from src.clients.storage.s3 import BucketVersioningError, S3Store


def _client(**overrides: Any) -> Any:
    args: dict[str, Any] = {
        'endpoint_url': 'http://127.0.0.1:9000',
        'region': 'us-east-1',
        'path_style': True,
        'pool': 4,
        'access_key_id': 'id',
        'secret_access_key': 'secret',
    }
    return make_s3_client(**{**args, **overrides})


def test_the_client_signs_with_s3v4_for_presigned_posts() -> None:
    client = _client()
    assert client.meta.config.signature_version == 's3v4'
    fields = client.generate_presigned_post('bucket', 'incoming/a/b', ExpiresIn=60)
    assert fields['fields']['x-amz-algorithm'] == 'AWS4-HMAC-SHA256'


def test_the_client_keeps_the_timeouts_retries_and_addressing_of_source_buckets() -> None:
    config = _client(path_style=True, pool=12).meta.config
    assert config.s3['addressing_style'] == 'path'
    assert config.max_pool_connections == 12
    assert (config.connect_timeout, config.read_timeout) == (10, 60)
    assert config.retries['mode'] == 'standard'
    assert _client(path_style=False).meta.config.s3['addressing_style'] == 'auto'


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


BUCKET = 'photos'
KEY = 'projects/7/derived/exports/a.zip'


def _stubbed(prefix: str = '') -> tuple[S3Store, Stubber]:
    client = _client()
    stubber = Stubber(client)
    stubber.activate()
    return S3Store(client, BUCKET, Path('/nonexistent-scratch'), prefix), stubber


def _listing(keys: list[str], *, token: str | None = None) -> dict:
    page: dict = {
        'IsTruncated': token is not None,
        'Contents': [{'Key': k, 'Size': 1} for k in keys],
        'KeyCount': len(keys),
    }
    if token is not None:
        page['NextContinuationToken'] = token
    return page


def test_exists_and_stat_use_head_and_a_404_is_missing() -> None:
    store, stubber = _stubbed()
    when = datetime(2026, 11, 1, tzinfo=UTC)
    stubber.add_response(
        'head_object',
        {'ContentLength': 5, 'LastModified': when},
        {'Bucket': BUCKET, 'Key': KEY},
    )
    stubber.add_client_error('head_object', 'NoSuchKey', http_status_code=404)
    stubber.add_client_error('head_object', 'NoSuchKey', http_status_code=404)
    assert store.stat(KEY) == (5, when.timestamp())
    assert not store.exists(KEY)
    with pytest.raises(FileNotFoundError):
        store.stat(KEY)
    stubber.assert_no_pending_responses()


def test_a_forbidden_head_is_an_error_not_a_missing_key() -> None:
    store, stubber = _stubbed()
    stubber.add_client_error('head_object', 'AccessDenied', http_status_code=403)
    with pytest.raises(ObjectForbiddenError):
        store.exists(KEY)


def test_open_read_streams_the_object_and_a_missing_key_is_file_not_found() -> None:
    store, stubber = _stubbed()
    stubber.add_response(
        'get_object',
        {'Body': StreamingBody(io.BytesIO(b'bytes'), 5)},
        {'Bucket': BUCKET, 'Key': KEY},
    )
    stubber.add_client_error('get_object', 'NoSuchKey', http_status_code=404)
    with store.open_read(KEY) as handle:
        assert handle.read() == b'bytes'
    with pytest.raises(FileNotFoundError):
        store.open_read(KEY)


def test_write_atomic_is_one_put_object() -> None:
    store, stubber = _stubbed()
    stubber.add_response('put_object', {}, {'Bucket': BUCKET, 'Key': KEY, 'Body': b'zip'})
    store.write_atomic(KEY, b'zip')
    stubber.assert_no_pending_responses()


def test_list_prefix_follows_two_pages_and_matches_whole_segments() -> None:
    store, stubber = _stubbed()
    stubber.add_response(
        'list_objects_v2',
        _listing(['projects/7/b.bin', 'projects/7/a.bin'], token='t1'),
        {'Bucket': BUCKET, 'Prefix': 'projects/7/'},
    )
    stubber.add_response(
        'list_objects_v2',
        _listing(['projects/7/sub/c.bin']),
        {'Bucket': BUCKET, 'Prefix': 'projects/7/', 'ContinuationToken': 't1'},
    )
    assert store.list_prefix('projects/7') == [
        'projects/7/a.bin',
        'projects/7/b.bin',
        'projects/7/sub/c.bin',
    ]
    stubber.assert_no_pending_responses()


def test_list_prefix_of_an_object_answers_that_key_and_of_nothing_an_empty_list() -> None:
    store, stubber = _stubbed()
    stubber.add_response('list_objects_v2', _listing([]), {'Bucket': BUCKET, 'Prefix': KEY + '/'})
    stubber.add_response(
        'head_object', {'ContentLength': 1, 'LastModified': datetime.now(UTC)}, None
    )
    assert store.list_prefix(KEY) == [KEY]
    stubber.add_response('list_objects_v2', _listing([]), None)
    stubber.add_client_error('head_object', 'NoSuchKey', http_status_code=404)
    assert store.list_prefix('projects/9') == []


def test_list_keys_pages_lazily_over_the_whole_root_and_stops_when_the_caller_does() -> None:
    store, stubber = _stubbed()
    stubber.add_response(
        'list_objects_v2',
        _listing(['a.bin', 'projects/7/b.bin'], token='t1'),
        {'Bucket': BUCKET, 'Prefix': ''},
    )
    keys = store.list_keys()
    assert next(keys) == 'a.bin'
    assert next(keys) == 'projects/7/b.bin'
    stubber.assert_no_pending_responses()


def test_list_keys_of_a_rooted_store_answers_keys_relative_to_the_root() -> None:
    store, stubber = _stubbed('incoming')
    stubber.add_response(
        'list_objects_v2',
        _listing(['incoming/cats/a.jpg']),
        {'Bucket': BUCKET, 'Prefix': 'incoming/'},
    )
    assert list(store.list_keys()) == ['cats/a.jpg']


def test_a_root_prefix_maps_to_an_s3_folder_and_back() -> None:
    store, stubber = _stubbed('incoming')
    stubber.add_response(
        'list_objects_v2',
        _listing(['incoming/cats/a.jpg']),
        {'Bucket': BUCKET, 'Prefix': 'incoming/cats/'},
    )
    assert store.list_prefix('cats') == ['cats/a.jpg']


def test_delete_prefix_of_1500_keys_is_two_delete_batches() -> None:
    store, stubber = _stubbed()
    keys = [f'projects/7/f{n:04d}' for n in range(1500)]
    stubber.add_response(
        'list_objects_v2', _listing(keys[:1000], token='t'), {'Bucket': BUCKET, 'Prefix': ANY}
    )
    stubber.add_response(
        'delete_objects',
        {},
        {'Bucket': BUCKET, 'Delete': {'Objects': [{'Key': k} for k in keys[:1000]], 'Quiet': True}},
    )
    stubber.add_response(
        'list_objects_v2',
        _listing(keys[1000:]),
        {'Bucket': BUCKET, 'Prefix': ANY, 'ContinuationToken': 't'},
    )
    stubber.add_response(
        'delete_objects',
        {},
        {'Bucket': BUCKET, 'Delete': {'Objects': [{'Key': k} for k in keys[1000:]], 'Quiet': True}},
    )
    stubber.add_client_error('head_object', 'NoSuchKey', http_status_code=404)
    assert store.delete_prefix('projects/7') == 1500
    stubber.assert_no_pending_responses()


def test_a_delete_that_leaves_objects_behind_raises() -> None:
    store, stubber = _stubbed()
    stubber.add_response('list_objects_v2', _listing(['projects/7/a']), None)
    stubber.add_response(
        'delete_objects',
        {'Errors': [{'Key': 'projects/7/a', 'Code': 'AccessDenied', 'Message': 'no'}]},
        None,
    )
    with pytest.raises(OSError, match='were not deleted'):
        store.delete_prefix('projects/7')


def test_delete_keys_removes_exactly_those_objects_under_the_store_prefix() -> None:
    store, stubber = _stubbed('incoming')
    keys = [f'a/1/{n}.jpg' for n in range(1500)]
    for chunk in (keys[:1000], keys[1000:]):
        stubber.add_response(
            'delete_objects',
            {},
            {
                'Bucket': BUCKET,
                'Delete': {'Objects': [{'Key': f'incoming/{k}'} for k in chunk], 'Quiet': True},
            },
        )
    assert store.delete_keys(keys) == 1500
    stubber.assert_no_pending_responses()


def test_delete_keys_of_nothing_calls_nothing() -> None:
    store, stubber = _stubbed()
    assert store.delete_keys([]) == 0
    stubber.assert_no_pending_responses()


def test_delete_keys_that_leaves_an_object_behind_raises() -> None:
    store, stubber = _stubbed()
    stubber.add_response(
        'delete_objects',
        {'Errors': [{'Key': 'a', 'Code': 'AccessDenied', 'Message': 'no'}]},
        None,
    )
    with pytest.raises(OSError, match='were not deleted'):
        store.delete_keys(['a'])


@pytest.mark.parametrize('status', ['Enabled', 'Suspended'])
def test_a_versioned_bucket_is_refused(status: str) -> None:
    store, stubber = _stubbed()
    stubber.add_response('get_bucket_versioning', {'Status': status}, {'Bucket': BUCKET})
    with pytest.raises(BucketVersioningError, match='keeps old versions'):
        store.check_unversioned()


def test_a_bucket_that_never_had_versioning_is_accepted() -> (
    None
):  # smoke: a bucket that never had versioning is accepted
    store, stubber = _stubbed()
    stubber.add_response('get_bucket_versioning', {}, {'Bucket': BUCKET})
    store.check_unversioned()


def test_a_server_that_does_not_implement_the_call_is_refused_with_its_own_sentence() -> None:
    store, stubber = _stubbed()
    stubber.add_client_error('get_bucket_versioning', 'NotImplemented', http_status_code=501)
    with pytest.raises(BucketVersioningError, match='could not be read'):
        store.check_unversioned()


def test_unsafe_keys_are_refused_before_any_call() -> None:
    store, _stubber = _stubbed()
    with pytest.raises(ValueError, match='unsafe storage key'):
        store.exists('projects/../etc')
