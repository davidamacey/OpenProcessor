"""``op.periodic.direct_upload_sweep``: old objects and old multipart uploads under ``incoming/``
go, new ones stay, and one tick is bounded.

The store's client is a botocore ``Stubber``: it fails a test on a call it was not told to expect,
and ``assert_no_pending_responses`` on a call that did not happen.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import pytest
from botocore.stub import Stubber

from src.clients.s3_client import make_s3_client
from src.services.periodic import direct_upload_sweep as sweep
from src.services.periodic.runner import PeriodicTickError


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

BUCKET = 'photos'
PREFIX = 'incoming/'
NOW = datetime.now(UTC)
OLD = NOW - timedelta(days=1, minutes=1)
NEW = NOW - timedelta(hours=23)


@pytest.fixture(autouse=True)
def bucket_store(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv('OP_STORAGE_URL', f's3://{BUCKET}')
    monkeypatch.setenv('OP_STORAGE_SCRATCH_ROOT', str(tmp_path / 'scratch'))
    monkeypatch.setenv('OP_STORAGE_S3_ENDPOINT', 'https://s3.internal.test')


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> Iterator[Stubber]:
    client = make_s3_client(
        endpoint_url='https://s3.internal.test',
        region='us-east-1',
        path_style=True,
        pool=1,
        access_key_id='AKIDEXAMPLESWEEP',
        secret_access_key='secret',
    )
    monkeypatch.setattr(sweep, 's3_client_for', lambda _settings: client)
    with Stubber(client) as stubber:
        yield stubber


def _expect_objects(
    stub: Stubber, items: list[tuple[str, datetime]], *, more: bool = False
) -> None:
    page: dict[str, Any] = {
        'Contents': [{'Key': key, 'LastModified': when} for key, when in items],
        'IsTruncated': more,
    }
    if more:
        page['NextContinuationToken'] = 'next'
    stub.add_response('list_objects_v2', page, {'Bucket': BUCKET, 'Prefix': PREFIX})


def _expect_delete(stub: Stubber, keys: list[str]) -> None:
    stub.add_response(
        'delete_objects',
        {},
        {'Bucket': BUCKET, 'Delete': {'Objects': [{'Key': k} for k in keys], 'Quiet': True}},
    )


def _expect_uploads(
    stub: Stubber,
    items: list[tuple[str, str, datetime]],
    *,
    markers: dict[str, str] | None = None,
    more: bool = False,
) -> None:
    page: dict[str, Any] = {
        'Uploads': [{'Key': k, 'UploadId': u, 'Initiated': t} for k, u, t in items],
        'IsTruncated': more,
    }
    if more:
        page['NextKeyMarker'] = items[-1][0]
        page['NextUploadIdMarker'] = items[-1][1]
    stub.add_response(
        'list_multipart_uploads', page, {'Bucket': BUCKET, 'Prefix': PREFIX, **(markers or {})}
    )


def _expect_abort(stub: Stubber, key: str, upload_id: str) -> None:
    stub.add_response(
        'abort_multipart_upload', {}, {'Bucket': BUCKET, 'Key': key, 'UploadId': upload_id}
    )


def test_an_old_object_and_an_old_multipart_upload_go_and_new_ones_stay(store: Stubber) -> None:
    _expect_objects(
        store,
        [('incoming/a/1/0.jpg', OLD), ('incoming/a/2/0.jpg', NEW), ('incoming/b/3/1.png', OLD)],
    )
    _expect_delete(store, ['incoming/a/1/0.jpg', 'incoming/b/3/1.png'])
    _expect_uploads(
        store, [('incoming/a/1/1.jpg', 'u-old', OLD), ('incoming/a/2/1.jpg', 'u-new', NEW)]
    )
    _expect_abort(store, 'incoming/a/1/1.jpg', 'u-old')
    report = asyncio.run(sweep.tick())
    assert report.done == ['incoming']
    store.assert_no_pending_responses()


def test_a_tick_with_nothing_old_deletes_and_aborts_nothing(store: Stubber) -> None:
    _expect_objects(store, [('incoming/a/2/0.jpg', NEW)])
    _expect_uploads(store, [('incoming/a/2/1.jpg', 'u-new', NEW)])
    asyncio.run(sweep.tick())
    store.assert_no_pending_responses()


def test_one_tick_deletes_at_most_1000_objects_and_the_next_takes_the_rest(store: Stubber) -> None:
    keys = [f'incoming/a/{i // 10}/{i % 10}.jpg' for i in range(1001)]
    _expect_objects(store, [(k, OLD) for k in keys[:1000]], more=True)
    _expect_delete(store, keys[:1000])
    _expect_uploads(store, [])
    asyncio.run(sweep.tick())
    store.assert_no_pending_responses()

    _expect_objects(store, [(keys[1000], OLD)])
    _expect_delete(store, [keys[1000]])
    _expect_uploads(store, [])
    asyncio.run(sweep.tick())
    store.assert_no_pending_responses()


def test_old_entries_behind_a_page_of_new_ones_are_still_found(store: Stubber) -> None:
    store.add_response(
        'list_objects_v2',
        {
            'Contents': [{'Key': f'incoming/a/{i}/0.jpg', 'LastModified': NEW} for i in range(3)],
            'IsTruncated': True,
            'NextContinuationToken': 'next',
        },
        {'Bucket': BUCKET, 'Prefix': PREFIX},
    )
    store.add_response(
        'list_objects_v2',
        {'Contents': [{'Key': 'incoming/z/9/0.jpg', 'LastModified': OLD}], 'IsTruncated': False},
        {'Bucket': BUCKET, 'Prefix': PREFIX, 'ContinuationToken': 'next'},
    )
    _expect_delete(store, ['incoming/z/9/0.jpg'])
    _expect_uploads(store, [('incoming/a/0/1.jpg', 'u-new', NEW)], more=True)
    _expect_uploads(
        store,
        [('incoming/z/9/1.jpg', 'u-old', OLD)],
        markers={'KeyMarker': 'incoming/a/0/1.jpg', 'UploadIdMarker': 'u-new'},
    )
    _expect_abort(store, 'incoming/z/9/1.jpg', 'u-old')
    asyncio.run(sweep.tick())
    store.assert_no_pending_responses()


def test_one_tick_aborts_at_most_100_multipart_uploads(store: Stubber) -> None:
    uploads = [(f'incoming/a/{i}/0.jpg', f'u-{i}', OLD) for i in range(101)]
    _expect_objects(store, [])
    _expect_uploads(store, uploads[:100], more=True)
    for key, upload_id, _ in uploads[:100]:
        _expect_abort(store, key, upload_id)
    asyncio.run(sweep.tick())
    store.assert_no_pending_responses()


def test_a_store_failure_fails_the_tick_without_naming_a_key(store: Stubber) -> None:
    store.add_client_error(
        'list_objects_v2',
        service_error_code='InternalError',
        http_status_code=500,
        expected_params={'Bucket': BUCKET, 'Prefix': PREFIX},
    )
    with pytest.raises(PeriodicTickError) as raised:
        asyncio.run(sweep.tick())
    assert 'incoming/' not in str(raised.value)


def test_a_key_the_store_refused_to_delete_fails_the_tick(store: Stubber) -> None:
    _expect_objects(store, [('incoming/a/1/0.jpg', OLD)])
    store.add_response(
        'delete_objects',
        {'Errors': [{'Key': 'incoming/a/1/0.jpg', 'Code': 'AccessDenied', 'Message': 'no'}]},
        {'Bucket': BUCKET, 'Delete': {'Objects': [{'Key': 'incoming/a/1/0.jpg'}], 'Quiet': True}},
    )
    with pytest.raises(PeriodicTickError):
        asyncio.run(sweep.tick())


def test_a_delete_the_store_answers_with_an_error_fails_the_tick(store: Stubber) -> None:
    _expect_objects(store, [('incoming/a/1/0.jpg', OLD)])
    store.add_client_error(
        'delete_objects',
        service_error_code='AccessDenied',
        http_status_code=403,
        expected_params={
            'Bucket': BUCKET,
            'Delete': {'Objects': [{'Key': 'incoming/a/1/0.jpg'}], 'Quiet': True},
        },
    )
    with pytest.raises(PeriodicTickError) as raised:
        asyncio.run(sweep.tick())
    assert 'incoming/' not in str(raised.value)


def test_with_a_folder_store_the_tick_does_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv('OP_STORAGE_URL', f'file://{tmp_path}')
    monkeypatch.setattr(sweep, 's3_client_for', _no_client)
    report = asyncio.run(sweep.tick())
    assert (report.done, report.failed, report.skipped_busy) == ([], {}, [])


def _no_client(_settings: object) -> None:
    raise AssertionError('a folder store has no bucket to sweep')
