"""Direct upload into the store's bucket: the finish route (``POST /uploads/direct/{id}/finish``).

The store's client is a botocore ``Stubber`` (it fails the test on a call it was not told to
expect, and ``assert_no_pending_responses`` on a call that did not happen); ``ingest_objects`` is a
fake, so no front or database is involved.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from _curation_app import SCOPED, shared_curation_app
from botocore.stub import Stubber
from fastapi.testclient import TestClient

from src.clients.s3_client import make_s3_client
from src.clients.storage import s3 as s3_module
from src.core.exceptions import EngineUnavailableError
from src.routers.curation import direct_upload_finish as route
from src.routers.curation._common import router
from src.services.curation import direct_upload_finish as service
from src.services.curation.ingest_models import IngestResult
from src.services.curation.object_ingest import ObjectIngestOutcome


if TYPE_CHECKING:
    import io
    from collections.abc import Iterator
    from pathlib import Path

    from src.services.curation.bulk_ingest.object_store import ObjectRef

BUCKET = 'photos'
ENDPOINT = 'https://s3.internal.test'
UPLOAD_ID = '0123456789abcdef0123456789abcdef'
FINISH_URL = f'{SCOPED}/uploads/direct/{UPLOAD_ID}/finish'
MIB = 1024 * 1024
MULTIPART_ID = 'multipart-0001'
SECRET = 'secret-value-that-never-leaves-the-server'


def _key(index: int, ext: str = '.jpg') -> str:
    return f'incoming/default/{UPLOAD_ID}/{index}{ext}'


@pytest.fixture(autouse=True)
def bucket_store(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv('OP_STORAGE_URL', f's3://{BUCKET}')
    monkeypatch.setenv('OP_STORAGE_SCRATCH_ROOT', str(tmp_path / 'scratch'))
    monkeypatch.setenv('OP_STORAGE_S3_ENDPOINT', ENDPOINT)
    monkeypatch.setenv('OP_UPLOAD_DIRECT', 'true')
    monkeypatch.delenv('OP_S3_MAX_OBJECT_MB', raising=False)


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> Iterator[Stubber]:
    """The store's client, stubbed. ``stub.events`` lists the calls the stubber answered."""
    client = make_s3_client(
        endpoint_url=ENDPOINT,
        region='us-east-1',
        path_style=True,
        pool=1,
        access_key_id='AKIDEXAMPLEFINISH',
        secret_access_key=SECRET,
    )
    monkeypatch.setattr(service, 's3_client_for', lambda _settings: client)
    monkeypatch.setattr(s3_module, 's3_client_for', lambda _settings: client)
    with Stubber(client) as stubber:
        yield stubber


@pytest.fixture
def ingested(monkeypatch: pytest.MonkeyPatch) -> list[list[ObjectRef]]:
    """The references that reached ``ingest_objects`` (a fake), one list per call."""
    calls: list[list[ObjectRef]] = []

    async def fake_ingest(
        _service: object, refs: list[ObjectRef], **_kw: Any
    ) -> ObjectIngestOutcome:
        calls.append(refs)
        return ObjectIngestOutcome()

    async def fake_service(_registry: object, *, stages: object = None) -> object:
        return object()

    monkeypatch.setattr(service, 'ingest_objects', fake_ingest)
    monkeypatch.setattr(route, 'get_ingest_service', fake_service)
    return calls


def _finish(*files: dict[str, Any], **extra: Any) -> Any:
    body = {'files': list(files), **extra}
    return TestClient(shared_curation_app(router)).post(FINISH_URL, json=body)


def _post_file(index: int, name: str = 'a.jpg', identifier: str | None = None) -> dict[str, Any]:
    return {'index': index, 'name': name, 'identifier': identifier or f'trip/{name}'}


def _multipart_file(index: int, *parts: tuple[int, str]) -> dict[str, Any]:
    return {
        **_post_file(index),
        'multipart_id': MULTIPART_ID,
        'parts': [{'number': n, 'etag': etag} for n, etag in parts],
    }


def _expect_head(
    stub: Stubber, index: int, size: int, content_type: str = 'image/jpeg', ext: str = '.jpg'
) -> None:
    stub.add_response(
        'head_object',
        {'ContentLength': size, 'ContentType': content_type, 'ETag': f'"etag-{index}"'},
        {'Bucket': BUCKET, 'Key': _key(index, ext)},
    )


def _expect_gone(stub: Stubber, index: int) -> None:
    stub.add_client_error(
        'head_object',
        service_error_code='404',
        http_status_code=404,
        expected_params={'Bucket': BUCKET, 'Key': _key(index)},
    )


def _expect_delete(stub: Stubber, *indexes: int) -> None:
    """The last step of every finish: ``S3Store.delete_prefix`` of the upload's folder lists it,
    deletes what it holds (the objects of ``indexes``) and asks whether the folder is an object."""
    stub.add_response(
        'list_objects_v2',
        {'Contents': [{'Key': _key(i)} for i in indexes], 'IsTruncated': False},
        {'Bucket': BUCKET, 'Prefix': f'incoming/default/{UPLOAD_ID}/'},
    )
    if indexes:
        stub.add_response(
            'delete_objects',
            {},
            {
                'Bucket': BUCKET,
                'Delete': {'Objects': [{'Key': _key(i)} for i in indexes], 'Quiet': True},
            },
        )
    stub.add_client_error(
        'head_object',
        service_error_code='404',
        http_status_code=404,
        expected_params={'Bucket': BUCKET, 'Key': f'incoming/default/{UPLOAD_ID}'},
    )


def _upload(index: int = 0) -> dict[str, Any]:
    return {'Bucket': BUCKET, 'Key': _key(index), 'UploadId': MULTIPART_ID}


def _expect_parts(stub: Stubber, *parts: tuple[int, int, str]) -> None:
    """The store's part list: ``(number, size, etag)`` each."""
    stub.add_response(
        'list_parts',
        {
            'Parts': [
                {'PartNumber': n, 'Size': size, 'ETag': f'"{etag}"'} for n, size, etag in parts
            ],
            'IsTruncated': False,
        },
        _upload(),
    )


def _expect_abort(stub: Stubber) -> None:
    stub.add_response('abort_multipart_upload', {}, _upload())


def _answer(resp: Any) -> list[tuple[int, str]]:
    assert resp.status_code == 200, resp.text
    return [(r['index'], r['error']) for r in resp.json()['rejected']]


# --- multipart files ----------------------------------------------------------------------------


def test_a_multipart_id_the_store_does_not_know_is_not_found(
    store: Stubber, ingested: list[list[ObjectRef]]
) -> None:
    store.add_client_error(
        'list_parts',
        service_error_code='NoSuchUpload',
        http_status_code=404,
        expected_params=_upload(),
    )
    _expect_gone(store, 0)
    _expect_delete(store)
    assert _answer(_finish(_multipart_file(0, (1, 'e1')))) == [(0, 'not_found')]
    store.assert_no_pending_responses()
    assert ingested == []


def test_a_finish_sent_again_after_a_503_ingests_the_file_the_first_one_completed(
    store: Stubber, ingested: list[list[ObjectRef]]
) -> None:
    """The first finish completed the multipart upload, then the engine's models were still loading (503):
    the store no longer lists the upload, but the photo is there and must not be dropped."""
    store.add_client_error(
        'list_parts',
        service_error_code='NoSuchUpload',
        http_status_code=404,
        expected_params=_upload(),
    )
    _expect_head(store, 0, 20 * MIB)
    _expect_delete(store, 0)
    assert _answer(_finish(_multipart_file(0, (1, 'e1')))) == []
    store.assert_no_pending_responses()
    assert [r.key for r in ingested[0]] == [_key(0)]


def test_a_part_above_the_signed_size_aborts_the_upload(
    store: Stubber, ingested: list[list[ObjectRef]]
) -> None:
    _expect_parts(store, (1, 16 * MIB + 1, 'e1'))
    _expect_abort(store)
    _expect_delete(store)
    assert _answer(_finish(_multipart_file(0, (1, 'e1')))) == [(0, 'bad_parts')]
    store.assert_no_pending_responses()
    assert ingested == []


def test_a_part_list_with_a_gap_aborts_the_upload(
    store: Stubber, ingested: list[list[ObjectRef]]
) -> None:
    _expect_parts(store, (1, 5 * MIB, 'e1'), (3, 5 * MIB, 'e3'))
    _expect_abort(store)
    _expect_delete(store)
    assert _answer(_finish(_multipart_file(0, (1, 'e1'), (3, 'e3')))) == [(0, 'bad_parts')]
    store.assert_no_pending_responses()
    assert ingested == []


@pytest.mark.parametrize(
    'requested',
    [[(1, 'e1'), (2, 'e2')], [(1, 'wrong-etag')]],
    ids=['a number the store did not list', 'an etag the store did not list'],
)
def test_a_requested_part_the_store_did_not_list_aborts_the_upload(
    store: Stubber, ingested: list[list[ObjectRef]], requested: list[tuple[int, str]]
) -> None:
    _expect_parts(store, (1, 5 * MIB, 'e1'))
    _expect_abort(store)
    _expect_delete(store)
    assert _answer(_finish(_multipart_file(0, *requested))) == [(0, 'bad_parts')]
    store.assert_no_pending_responses()
    assert ingested == []


def test_parts_that_total_more_than_the_object_limit_abort_and_delete(
    store: Stubber, ingested: list[list[ObjectRef]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_S3_MAX_OBJECT_MB', '4')
    _expect_parts(store, (1, 3 * MIB, 'e1'), (2, 3 * MIB, 'e2'))
    _expect_abort(store)
    _expect_delete(store)
    assert _answer(_finish(_multipart_file(0, (1, 'e1'), (2, 'e2')))) == [(0, 'too_large')]
    store.assert_no_pending_responses()
    assert ingested == []


def test_a_multipart_file_is_completed_with_the_requested_parts_then_ingested(
    store: Stubber, ingested: list[list[ObjectRef]]
) -> None:
    _expect_parts(store, (1, 16 * MIB, 'e1'), (2, 4 * MIB, 'e2'))
    store.add_response(
        'complete_multipart_upload',
        {'Bucket': BUCKET, 'Key': _key(0), 'ETag': '"done"'},
        {
            **_upload(),
            'MultipartUpload': {
                'Parts': [{'PartNumber': 1, 'ETag': 'e1'}, {'PartNumber': 2, 'ETag': 'e2'}]
            },
        },
    )
    _expect_head(store, 0, 20 * MIB)
    _expect_delete(store, 0)
    assert _answer(_finish(_multipart_file(0, (2, 'e2'), (1, 'e1')))) == []
    store.assert_no_pending_responses()
    assert [(r.key, r.size) for r in ingested[0]] == [(_key(0), 20 * MIB)]


# --- the object itself --------------------------------------------------------------------------


def test_an_index_of_another_upload_is_not_found(
    store: Stubber, ingested: list[list[ObjectRef]]
) -> None:
    _expect_gone(store, 7)
    _expect_delete(store)
    assert _answer(_finish(_post_file(7))) == [(7, 'not_found')]
    store.assert_no_pending_responses()
    assert ingested == []


@pytest.mark.parametrize(
    ('size', 'content_type', 'error'),
    [
        (0, 'image/jpeg', 'too_large'),
        (5 * MIB + 1, 'image/jpeg', 'too_large'),
        (1000, 'application/pdf', 'bad_type'),
        (1000, 'text/html', 'bad_type'),
    ],
    ids=['empty', 'above the object limit', 'a pdf', 'html'],
)
def test_a_bad_object_is_rejected_and_deleted(
    store: Stubber,
    ingested: list[list[ObjectRef]],
    monkeypatch: pytest.MonkeyPatch,
    size: int,
    content_type: str,
    error: str,
) -> None:
    monkeypatch.setenv('OP_S3_MAX_OBJECT_MB', '5')
    _expect_head(store, 0, size, content_type)
    _expect_delete(store, 0)
    assert _answer(_finish(_post_file(0))) == [(0, error)]
    store.assert_no_pending_responses()
    assert ingested == []


@pytest.mark.usefixtures('curation_env')
def test_a_running_total_above_the_request_limit_rejects_the_file_that_crosses_it(
    store: Stubber, ingested: list[list[ObjectRef]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_UPLOAD_MAX_BYTES_PER_REQUEST', '1500')
    _expect_head(store, 0, 1000)
    _expect_head(store, 1, 600)
    _expect_delete(store, 0, 1)
    assert _answer(_finish(_post_file(0), _post_file(1))) == [(1, 'too_large')]
    store.assert_no_pending_responses()
    assert [r.key for r in ingested[0]] == [_key(0)]


def test_an_extension_that_is_not_accepted_is_bad_type_without_a_store_call(
    store: Stubber, ingested: list[list[ObjectRef]]
) -> None:
    """No object is read for the file (the stubbed calls are the clean-up of the folder)."""
    _expect_delete(store)
    assert _answer(_finish(_post_file(0, 'notes.PDF'), _post_file(1, 'no_extension'))) == [
        (0, 'bad_type'),
        (1, 'bad_type'),
    ]
    store.assert_no_pending_responses()
    assert ingested == []


def test_a_store_error_is_failed(store: Stubber, ingested: list[list[ObjectRef]]) -> None:
    store.add_client_error(
        'head_object',
        service_error_code='InternalError',
        http_status_code=500,
        expected_params={'Bucket': BUCKET, 'Key': _key(0)},
    )
    _expect_delete(store)
    assert _answer(_finish(_post_file(0))) == [(0, 'failed')]
    store.assert_no_pending_responses()
    assert ingested == []


# --- the good path ------------------------------------------------------------------------------


def test_three_good_files_are_ingested_in_one_call_then_deleted(
    store: Stubber, ingested: list[list[ObjectRef]], monkeypatch: pytest.MonkeyPatch
) -> None:
    order: list[str] = []
    real_delete = store.client.delete_objects

    def delete_objects(**kwargs: Any) -> Any:
        order.append(f'delete after {len(ingested)} ingest call')
        return real_delete(**kwargs)

    monkeypatch.setattr(store.client, 'delete_objects', delete_objects)
    for index, size in enumerate((1000, 2000, 3000)):
        _expect_head(store, index, size)
    _expect_delete(store, 0, 1, 2)
    resp = _finish(_post_file(0), _post_file(1, 'b.JPG'), _post_file(2, 'c.jpg'))
    assert _answer(resp) == []
    store.assert_no_pending_responses()
    assert len(ingested) == 1
    assert [(r.bucket, r.key, r.etag, r.size) for r in ingested[0]] == [
        (BUCKET, _key(i), f'etag-{i}', size) for i, size in enumerate((1000, 2000, 3000))
    ]
    assert order == ['delete after 1 ingest call'], 'the incoming objects go after the ingest'
    assert resp.json()['ingest']['status'] == 'success'


def test_the_answer_carries_the_ingest_results(
    store: Stubber, ingested: list[list[ObjectRef]], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fake_ingest(
        _service: object, refs: list[ObjectRef], **_kw: Any
    ) -> ObjectIngestOutcome:
        return ObjectIngestOutcome(
            duplicates=[IngestResult(status='duplicate', image_id='img-1', image_path='p')]
        )

    monkeypatch.setattr(service, 'ingest_objects', fake_ingest)
    _expect_head(store, 0, 1000)
    _expect_delete(store, 0)
    body = _finish(_post_file(0)).json()
    assert body['ingest']['summary']['duplicates'] == 1
    assert body['ingest']['results'][0]['image_id'] == 'img-1'


def test_a_finish_sent_twice_rejects_every_file_the_second_time(
    store: Stubber, ingested: list[list[ObjectRef]]
) -> None:
    _expect_head(store, 0, 1000)
    _expect_delete(store, 0)
    assert _answer(_finish(_post_file(0))) == []
    _expect_gone(store, 0)
    _expect_delete(store)
    assert _answer(_finish(_post_file(0))) == [(0, 'not_found')]
    store.assert_no_pending_responses()
    assert len(ingested) == 1, 'the second finish has nothing to ingest, so it makes no call'


def test_a_failed_clean_up_does_not_fail_the_finish(
    store: Stubber, ingested: list[list[ObjectRef]]
) -> None:
    """The photos are ingested by then; the hourly sweep removes what is left."""
    _expect_head(store, 0, 1000)
    store.add_client_error(
        'list_objects_v2',
        service_error_code='InternalError',
        http_status_code=500,
        expected_params={'Bucket': BUCKET, 'Prefix': f'incoming/default/{UPLOAD_ID}/'},
    )
    assert _answer(_finish(_post_file(0))) == []
    store.assert_no_pending_responses()
    assert len(ingested) == 1


def test_a_front_that_cannot_answer_keeps_the_objects(
    store: Stubber, monkeypatch: pytest.MonkeyPatch, ingested: list[list[ObjectRef]]
) -> None:
    """The error rises (the app answers 503) and the accepted objects stay in the bucket."""
    listed: list[dict[str, Any]] = []
    monkeypatch.setattr(store.client, 'list_objects_v2', lambda **kw: listed.append(kw))

    async def failing(_service: object, _refs: list[ObjectRef], **_kw: Any) -> ObjectIngestOutcome:
        raise EngineUnavailableError('front down')

    monkeypatch.setattr(service, 'ingest_objects', failing)
    _expect_head(store, 0, 1000)
    with pytest.raises(EngineUnavailableError):
        _finish(_post_file(0))
    store.assert_no_pending_responses()
    assert listed == [], 'the folder of the upload is not touched'


def test_a_finish_without_a_source_records_upload(
    store: Stubber, monkeypatch: pytest.MonkeyPatch
) -> None:
    sources: list[str] = []

    async def fake_ingest(
        _service: object, _refs: list[ObjectRef], **kw: Any
    ) -> ObjectIngestOutcome:
        sources.append(kw['source'])
        return ObjectIngestOutcome()

    async def fake_service(_registry: object, *, stages: object = None) -> object:
        return object()

    monkeypatch.setattr(service, 'ingest_objects', fake_ingest)
    monkeypatch.setattr(route, 'get_ingest_service', fake_service)
    _expect_head(store, 0, 1000)
    _expect_delete(store, 0)
    assert _answer(_finish(_post_file(0))) == []
    assert sources == ['upload']


def test_the_photos_own_names_reach_the_ingest_in_the_order_of_the_refs(
    store: Stubber, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[list[str], list[str | None] | None, str]] = []

    async def fake_ingest(
        _service: object, refs: list[ObjectRef], **kw: Any
    ) -> ObjectIngestOutcome:
        seen.append(([r.key for r in refs], kw['identifiers'], kw['source']))
        return ObjectIngestOutcome()

    async def fake_service(_registry: object, *, stages: object = None) -> object:
        return object()

    monkeypatch.setattr(service, 'ingest_objects', fake_ingest)
    monkeypatch.setattr(route, 'get_ingest_service', fake_service)
    _expect_head(store, 0, 1000)
    _expect_gone(store, 1)  # a rejected file's name is not passed on
    _expect_head(store, 2, 3000)
    _expect_delete(store, 0, 1, 2)
    resp = _finish(
        _post_file(0, 'a.jpg', 'trip/day 1/a.jpg'),
        _post_file(1, 'b.jpg', 'trip/b.jpg'),
        _post_file(2, 'c.jpg', 'c.jpg'),
        source='archive_2024',
    )
    assert _answer(resp) == [(1, 'not_found')]
    assert seen == [([_key(0), _key(2)], ['trip/day 1/a.jpg', 'c.jpg'], 'archive_2024')]


# --- the request --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    'body',
    [
        {'files': []},
        {'files': [{**_post_file(0), 'index': -1}]},
        {'files': [{**_post_file(0), 'name': ''}]},
        {'files': [{**_post_file(0), 'name': 'x' * 256}]},
        {'files': [_post_file(0), _post_file(0, 'b.jpg')]},
        {'files': [{**_post_file(0), 'multipart_id': 'm'}]},
        {'files': [{**_post_file(0), 'parts': [{'number': 1, 'etag': 'e'}]}]},
        {'files': [_multipart_file(0, (65, 'e'))]},
        {'files': [_multipart_file(0, (1, 'e' * 257))]},
        {'files': [{**_post_file(0), 'key': 'incoming/other/x/0.jpg'}]},
        {'files': [{'index': 0, 'name': 'a.jpg'}]},
        {'files': [{**_post_file(0), 'identifier': ''}]},
        {'files': [{**_post_file(0), 'identifier': 'x' * 2049}]},
        {'files': [_post_file(0)], 'source': ''},
        {'files': [_post_file(0)], 'source': 'x' * 121},
    ],
    ids=[
        'no files',
        'negative index',
        'empty name',
        'long name',
        'duplicate index',
        'multipart_id without parts',
        'parts without multipart_id',
        'part number above 64',
        'etag above 256',
        'a key in the request',
        'no identifier',
        'empty identifier',
        'long identifier',
        'empty source',
        'long source',
    ],
)
def test_a_malformed_request_is_422(store: Stubber, body: dict[str, Any]) -> None:
    resp = TestClient(shared_curation_app(router)).post(FINISH_URL, json=body)
    assert resp.status_code == 422
    store.assert_no_pending_responses()


@pytest.mark.parametrize('upload_id', ['0123', UPLOAD_ID.upper(), UPLOAD_ID + '0', 'g' * 32])
def test_an_upload_id_that_is_not_32_lowercase_hex_is_422(store: Stubber, upload_id: str) -> None:
    resp = TestClient(shared_curation_app(router)).post(
        f'{SCOPED}/uploads/direct/{upload_id}/finish', json={'files': [_post_file(0)]}
    )
    assert resp.status_code == 422


@pytest.mark.usefixtures('curation_env')
def test_more_files_than_the_upload_limit_is_422(
    store: Stubber, ingested: list[list[ObjectRef]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_UPLOAD_MAX_IMAGES_PER_REQUEST', '2')
    resp = _finish(*(_post_file(i) for i in range(3)))
    assert resp.status_code == 422
    assert resp.json()['detail']['error'] == 'upload_too_large'
    store.assert_no_pending_responses()


def test_finish_is_off_until_direct_upload_is_switched_on(
    store: Stubber, ingested: list[list[ObjectRef]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv('OP_UPLOAD_DIRECT')
    resp = _finish(_post_file(0))
    assert resp.status_code == 409
    assert resp.json()['detail']['error'] == 'direct_upload_off'


# --- logs ---------------------------------------------------------------------------------------


def test_finish_logs_no_url_key_or_etag(
    store: Stubber, ingested: list[list[ObjectRef]], app_logs: io.StringIO
) -> None:
    _expect_head(store, 0, 1000)
    _expect_head(store, 1, 0)
    store.add_client_error(
        'head_object',
        service_error_code='InternalError',
        http_status_code=500,
        expected_params={'Bucket': BUCKET, 'Key': _key(2)},
    )
    _expect_delete(store, 0, 1)
    assert _answer(_finish(_post_file(0), _post_file(1), _post_file(2))) == [
        (1, 'too_large'),
        (2, 'failed'),
    ]
    logged = app_logs.getvalue()
    assert 'direct_upload_finished' in logged, 'nothing was rendered: the test checked nothing'
    # The upload id is in the request path the test client logs; the application logs no key.
    secrets = [_key(0), _key(1), _key(2), 'etag-0', ENDPOINT, SECRET]
    assert [s for s in secrets if s in logged] == []
