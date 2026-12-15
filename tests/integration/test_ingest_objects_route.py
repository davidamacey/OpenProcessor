"""``POST /ingest/objects`` against the real app with the Triton and
object-store boundaries faked: the fail-closed allow-list, the stored object
reference, the no-download skip of an already stored version, and per-object failure
classification."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from _fake_object_store import FakeObjectStore
from _object_front_fake import install_object_front

from integration.ingest_fakes import FakePEEncoder, FakeTritonPool, curation_app, jpeg_bytes
from src.routers.curation import ingest_objects


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from _object_front_fake import ObjectFront
    from _record_fake import Record
    from fastapi.testclient import TestClient

    from src.services.curation.bulk_ingest.object_store import ObjectRef
    from src.services.curation.ingest import CurationIngestService
    from src.services.curation.object_ingest import ObjectIngestOutcome

pytestmark = pytest.mark.integration
URL = '/curation/projects/default/ingest/objects'


@pytest.fixture
def store() -> FakeObjectStore:
    fake = FakeObjectStore()
    for i in range(3):
        fake.put('imgs', f'in/a{i}.jpg', jpeg_bytes(100 + i))
    return fake


@pytest.fixture
def front(store: FakeObjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ObjectFront:
    return install_object_front(store, tmp_path, monkeypatch)


@pytest.fixture
def client(
    store: FakeObjectStore,
    front: ObjectFront,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[TestClient]:
    monkeypatch.setenv('OP_S3_ALLOWED', 'imgs/in/')
    monkeypatch.setattr(ingest_objects, 'get_object_store', lambda: store)
    with curation_app(FakeTritonPool(), monkeypatch, pe_encoder=FakePEEncoder()) as c:
        yield c


def _items(store: FakeObjectStore, *keys: str, bucket: str = 'imgs') -> list[dict[str, object]]:
    return [{'bucket': bucket, 'key': k, 'etag': store.ref(bucket, k).etag} for k in keys]


def test_s3_is_off_until_configured(
    store: FakeObjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv('OP_S3_ALLOWED', raising=False)
    with curation_app(FakeTritonPool(), monkeypatch, pe_encoder=FakePEEncoder()) as c:
        resp = c.post(URL, json={'items': _items(store, 'in/a0.jpg')})
    assert resp.status_code == 503
    assert resp.json()['detail']['error'] == 's3_not_configured'
    assert store.get_calls == []


def test_outside_the_allow_list_is_refused_without_a_fetch(
    client: TestClient, store: FakeObjectStore
) -> None:
    store.put('imgs', 'private/x.jpg', jpeg_bytes(1))
    store.put('other', 'in/y.jpg', jpeg_bytes(2))
    for bucket, key in (('imgs', 'private/x.jpg'), ('other', 'in/y.jpg')):
        resp = client.post(URL, json={'items': [{'bucket': bucket, 'key': key}]})
        assert resp.status_code == 422, resp.text
        assert resp.json()['detail']['error'] == 's3_not_allowed'
    assert store.get_calls == []


def test_ingest_stores_the_reference_and_a_restored_version_is_not_downloaded_again(
    client: TestClient, store: FakeObjectStore, record_rows: Record
) -> None:
    items = _items(store, 'in/a0.jpg', 'in/a1.jpg')
    first = client.post(URL, json={'items': items, 'source': 's3_test'})
    assert first.status_code == 200, first.text
    assert first.json()['summary']['successful'] == 2
    expected = {store.ref('imgs', k).to_uri() for k in ('in/a0.jpg', 'in/a1.jpg')}
    assert {p.source_identifier for p in record_rows.photos.values()} == expected
    assert {r['source_identifier'] for r in first.json()['results']} == expected
    assert {p.source for p in record_rows.photos.values()} == {'s3_test'}

    gets = len(store.get_calls)
    again = client.post(URL, json={'items': items})
    assert again.json()['summary']['duplicates'] == 2
    assert [r['status'] for r in again.json()['results']] == ['duplicate', 'duplicate']
    assert len(store.get_calls) == gets  # the exact versions are stored: no GET


def test_the_front_lands_and_keeps_only_the_objects_not_already_stored(
    client: TestClient, store: FakeObjectStore, front: ObjectFront, record_rows: Record
) -> None:
    client.post(URL, json={'items': _items(store, 'in/a0.jpg')})
    both = client.post(URL, json={'items': _items(store, 'in/a0.jpg', 'in/a1.jpg')})
    assert [r['status'] for r in both.json()['results']] == ['duplicate', 'success']
    lands = [keys for call, keys in front.calls if call == 'land']
    assert lands == [['imgs/in/a0.jpg'], ['imgs/in/a1.jpg']]
    keeps = [keys for call, keys in front.calls if call == 'keep']
    assert len(keeps) == 2
    assert all(key.startswith('landing/12/') for batch in keeps for key in batch)
    stored = {p.source_identifier for p in record_rows.photos.values()}
    assert stored == {store.ref('imgs', k).to_uri() for k in ('in/a0.jpg', 'in/a1.jpg')}


def test_an_unreachable_front_is_a_retryable_503_and_stores_nothing(
    client: TestClient,
    store: FakeObjectStore,
    front: ObjectFront,
    record_rows: Record,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.clients.photo_path_errors import PhotoPathUnavailableError

    async def down(*_args: object) -> None:
        raise PhotoPathUnavailableError('connection refused')

    monkeypatch.setattr(front, 'land', down)
    resp = client.post(URL, json={'items': _items(store, 'in/a0.jpg')})
    assert resp.status_code == 503
    assert 'Retry-After' in resp.headers
    assert record_rows.photos == {}


def test_each_failure_is_classified_and_the_rest_of_the_batch_succeeds(
    client: TestClient, store: FakeObjectStore
) -> None:
    store.put('imgs', 'in/gone.jpg', jpeg_bytes(7))
    store.put('imgs', 'in/denied.jpg', jpeg_bytes(8))
    store.put('imgs', 'in/flaky.jpg', jpeg_bytes(9))
    store.put('imgs', 'in/notes.txt', b'hello')
    store.fail('imgs', 'in/gone.jpg', 'gone')
    store.fail('imgs', 'in/denied.jpg', 'forbidden')
    store.fail('imgs', 'in/flaky.jpg', 'transient')
    keys = ['in/a2.jpg', 'in/gone.jpg', 'in/denied.jpg', 'in/flaky.jpg', 'in/notes.txt']
    resp = client.post(URL, json={'items': _items(store, *keys)})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body['status'] == 'partial'
    kinds = {
        r['source_identifier'].split('/', 3)[3].split('#')[0]: r['error_kind']
        for r in body['results']
    }
    assert kinds == {
        'in/a2.jpg': None,
        'in/gone.jpg': 'gone',
        'in/denied.jpg': 'forbidden',
        'in/flaky.jpg': 'fetch_error',
        'in/notes.txt': 'unsupported_type',
    }


def test_an_object_over_the_size_cap_fails_alone(
    client: TestClient, store: FakeObjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_S3_MAX_OBJECT_MB', '1')
    store.put('imgs', 'in/huge.jpg', b'\xff\xd8' + b'0' * (2 * 1024 * 1024))
    resp = client.post(URL, json={'items': _items(store, 'in/a0.jpg', 'in/huge.jpg')})
    by_status = {r['status']: r for r in resp.json()['results']}
    assert by_status['failed']['error_kind'] == 'too_large'
    assert by_status['success']
    assert 'in/huge.jpg' not in store.get_calls  # rejected from its size, never downloaded


@pytest.fixture
def names(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """The route passes no names (the library source has none); this gives the flow the names a
    direct upload's finish gives it, by object key, so the real flow runs under them."""
    named: dict[str, str] = {}
    real = ingest_objects.ingest_objects

    async def with_names(
        service: CurationIngestService, refs: list[ObjectRef], **kw: Any
    ) -> ObjectIngestOutcome:
        return await real(service, refs, identifiers=[named.get(r.key) for r in refs], **kw)

    monkeypatch.setattr(ingest_objects, 'ingest_objects', with_names)
    return named


def test_a_named_object_is_stored_and_answered_under_its_name(
    client: TestClient, store: FakeObjectStore, names: dict[str, str], record_rows: Record
) -> None:
    names['in/a0.jpg'] = 'trip/a0.jpg'
    resp = client.post(URL, json={'items': _items(store, 'in/a0.jpg')})
    assert resp.status_code == 200, resp.text
    assert [r['source_identifier'] for r in resp.json()['results']] == ['trip/a0.jpg']
    assert {p.source_identifier for p in record_rows.photos.values()} == {'trip/a0.jpg'}


def test_the_same_file_under_the_same_name_is_one_photo(
    client: TestClient, store: FakeObjectStore, names: dict[str, str], record_rows: Record
) -> None:
    store.put('imgs', 'in/copy.jpg', jpeg_bytes(100))  # the bytes of in/a0.jpg
    names.update({'in/a0.jpg': 'trip/a0.jpg', 'in/copy.jpg': 'trip/a0.jpg'})
    first = client.post(URL, json={'items': _items(store, 'in/a0.jpg')}).json()
    second = client.post(URL, json={'items': _items(store, 'in/copy.jpg')}).json()
    assert second['summary']['duplicates'] == 1
    assert second['results'][0]['status'] == 'duplicate'
    assert second['results'][0]['image_id'] == first['results'][0]['image_id']
    assert second['results'][0]['source_identifier'] == 'trip/a0.jpg'
    assert len(record_rows.photos) == 1


def test_two_different_photos_with_one_name_are_two_photos(
    client: TestClient, store: FakeObjectStore, names: dict[str, str], record_rows: Record
) -> None:
    names.update({'in/a0.jpg': 'IMG_0001.jpg', 'in/a1.jpg': 'IMG_0001.jpg'})
    client.post(URL, json={'items': _items(store, 'in/a0.jpg')})
    resp = client.post(URL, json={'items': _items(store, 'in/a1.jpg')})
    assert resp.json()['results'][0]['status'] == 'success'
    assert len(record_rows.photos) == 2


def test_presign_gives_a_url_only_inside_the_allow_list(
    client: TestClient, store: FakeObjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ingest_objects, 'get_object_store', lambda: store)
    ok = client.post(
        '/curation/projects/default/ingest/objects/presign',
        json={'source_identifier': store.ref('imgs', 'in/a0.jpg').to_uri(), 'expires_in': 120},
    )
    assert ok.status_code == 200, ok.text
    assert ok.json()['url'] == 'https://fake.example/imgs/in/a0.jpg?expires=120'
    assert ok.json()['expires_in'] == 120
    store.put('imgs', 'private/x.jpg', jpeg_bytes(3))
    denied = client.post(
        '/curation/projects/default/ingest/objects/presign',
        json={'source_identifier': store.ref('imgs', 'private/x.jpg').to_uri()},
    )
    assert denied.status_code == 422
