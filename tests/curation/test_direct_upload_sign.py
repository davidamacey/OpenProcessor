"""Direct upload into the store's bucket: the sign route and the refusal of the store's own
``incoming/`` prefix on ``/ingest/objects``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from _curation_app import SCOPED, curation_test_app
from fastapi.testclient import TestClient

from src.routers.curation import ingest_objects as ingest_objects_route
from src.routers.curation._common import _registry_dep, router
from src.services.curation.object_ingest import ObjectIngestOutcome


if TYPE_CHECKING:
    from pathlib import Path

    from src.services.curation.bulk_ingest.object_store import ObjectRef

OBJECTS_URL = f'{SCOPED}/ingest/objects'
STORE_BUCKET = 'photos'


@pytest.fixture
def bucket_store(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv('OP_STORAGE_URL', f's3://{STORE_BUCKET}')
    monkeypatch.setenv('OP_STORAGE_SCRATCH_ROOT', str(tmp_path / 'scratch'))
    monkeypatch.setenv('OP_STORAGE_S3_ENDPOINT', 'https://s3.internal.test')
    for name in ('OP_STORAGE_S3_ACCESS_KEY_ID_FILE', 'OP_STORAGE_S3_SECRET_ACCESS_KEY_FILE'):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def ingested(monkeypatch: pytest.MonkeyPatch) -> list[list[ObjectRef]]:
    """The references that reached ``ingest_objects`` (a fake: no front, no database)."""
    calls: list[list[ObjectRef]] = []

    async def fake_ingest(_service: object, refs: list[ObjectRef], **_kw: Any) -> Any:
        calls.append(refs)
        return ObjectIngestOutcome()

    async def fake_service(_registry: object) -> object:
        return object()

    monkeypatch.setattr(ingest_objects_route, 'ingest_objects', fake_ingest)
    monkeypatch.setattr(ingest_objects_route, 'get_ingest_service', fake_service)
    return calls


def _objects_client() -> TestClient:
    app = curation_test_app(router)
    app.dependency_overrides[_registry_dep] = object
    return TestClient(app)


def _post_object(bucket: str, key: str) -> Any:
    return _objects_client().post(OBJECTS_URL, json={'items': [{'bucket': bucket, 'key': key}]})


@pytest.mark.usefixtures('bucket_store')
@pytest.mark.parametrize(
    'key',
    [
        'incoming/other-slug/0123456789abcdef0123456789abcdef/0.jpg',
        '/incoming/other-slug/0123456789abcdef0123456789abcdef/0.jpg',
        'x/../incoming/other-slug/0123456789abcdef0123456789abcdef/0.jpg',
    ],
)
def test_a_pending_upload_of_the_store_bucket_is_refused(
    monkeypatch: pytest.MonkeyPatch, ingested: list[list[ObjectRef]], key: str
) -> None:
    # The operator listed the store's bucket as a source: the refusal still holds.
    monkeypatch.setenv('OP_S3_ALLOWED', STORE_BUCKET)
    resp = _post_object(STORE_BUCKET, key)
    assert resp.status_code == 422, resp.text
    assert resp.json()['detail']['error'] == 'store_incoming_refused'
    assert key not in resp.text
    assert ingested == []


@pytest.mark.usefixtures('bucket_store')
def test_the_same_key_in_another_bucket_goes_to_the_allow_list(
    monkeypatch: pytest.MonkeyPatch, ingested: list[list[ObjectRef]]
) -> None:
    key = 'incoming/other-slug/0123456789abcdef0123456789abcdef/0.jpg'
    monkeypatch.setenv('OP_S3_ALLOWED', STORE_BUCKET)
    resp = _post_object('imgs', key)
    assert resp.status_code == 422, resp.text
    assert resp.json()['detail']['error'] == 's3_not_allowed'

    monkeypatch.setenv('OP_S3_ALLOWED', 'imgs')
    assert _post_object('imgs', key).status_code == 200
    assert [(r.bucket, r.key) for r in ingested[0]] == [('imgs', key)]


@pytest.mark.usefixtures('bucket_store')
def test_other_keys_of_the_store_bucket_go_to_the_allow_list(
    monkeypatch: pytest.MonkeyPatch, ingested: list[list[ObjectRef]]
) -> None:
    monkeypatch.setenv('OP_S3_ALLOWED', STORE_BUCKET)
    assert _post_object(STORE_BUCKET, 'incomingx/a.jpg').status_code == 200
    assert len(ingested) == 1


def test_a_local_store_has_no_bucket_to_refuse(
    monkeypatch: pytest.MonkeyPatch, ingested: list[list[ObjectRef]]
) -> None:
    monkeypatch.setenv('OP_STORAGE_URL', 'file:///data/store')
    monkeypatch.setenv('OP_S3_ALLOWED', STORE_BUCKET)
    assert _post_object(STORE_BUCKET, 'incoming/a/b/0.jpg').status_code == 200
    assert len(ingested) == 1
