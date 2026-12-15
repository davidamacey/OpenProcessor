"""The store's own bucket is never a source, even when an operator lists it in ``OP_S3_ALLOWED``.

It holds every project's originals and pending direct uploads, so every route that reads or signs
by bucket and key refuses it whole (422 ``store_bucket_refused``) before it reads anything: the
ingest by object key, the presigned download, the bulk preview and an S3 ingest source. The one
reader of its ``incoming/`` prefix is the finish route of a direct upload, through
``ingest_objects`` and the front's ``land``, never the allow list.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from _curation_app import SCOPED, shared_curation_app
from fastapi import HTTPException
from fastapi.testclient import TestClient

from src.routers.curation import ingest_bulk_preview, ingest_objects as ingest_objects_route
from src.routers.curation._common import _registry_dep, router
from src.routers.curation.ingest_sources import check_definition
from src.services.curation.bulk_ingest.object_store import (
    S3Config,
    S3NotAllowedError,
    StoreBucketRefusedError,
)
from src.services.curation.bulk_ingest.sources import IngestSource
from src.services.curation.object_ingest import ObjectIngestOutcome


if TYPE_CHECKING:
    from pathlib import Path

    from src.services.curation.bulk_ingest.object_store import ObjectRef

STORE_BUCKET = 'photos'
ORIGINAL = 'projects/12/originals/ab/' + 'ab' * 32
PENDING = 'incoming/other-slug/0123456789abcdef0123456789abcdef/0.jpg'
STORE_KEYS = [
    ORIGINAL,
    PENDING,
    '/incoming/other-slug/0123456789abcdef0123456789abcdef/0.jpg',
    'x/../incoming/other-slug/0123456789abcdef0123456789abcdef/0.jpg',
]


@pytest.fixture(autouse=True)
def store_listed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A bucket store whose bucket the operator also listed as a source."""
    monkeypatch.setenv('OP_STORAGE_URL', f's3://{STORE_BUCKET}')
    monkeypatch.setenv('OP_STORAGE_SCRATCH_ROOT', str(tmp_path / 'scratch'))
    monkeypatch.setenv('OP_S3_ALLOWED', f'{STORE_BUCKET},imgs')


class _NoStore:
    """An object store no refused request may reach."""

    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f'the store was asked {name!r} for a refused bucket')


@pytest.fixture
def ingested(monkeypatch: pytest.MonkeyPatch) -> list[list[ObjectRef]]:
    """The references that reached ``ingest_objects`` (a fake: no front, no database)."""
    calls: list[list[ObjectRef]] = []

    async def fake_ingest(_service: object, refs: list[ObjectRef], **_kw: Any) -> Any:
        calls.append(refs)
        return ObjectIngestOutcome()

    async def fake_service(_registry: object, *, stages: object = None) -> object:
        return object()

    monkeypatch.setattr(ingest_objects_route, 'ingest_objects', fake_ingest)
    monkeypatch.setattr(ingest_objects_route, 'get_ingest_service', fake_service)
    monkeypatch.setattr(ingest_objects_route, 'get_object_store', _NoStore)
    monkeypatch.setattr(ingest_bulk_preview, 'get_object_store', _NoStore)
    return calls


def _client() -> TestClient:
    app = shared_curation_app(router)
    app.dependency_overrides[_registry_dep] = object
    return TestClient(app)


def _assert_refused(resp: Any, key: str = '') -> None:
    assert resp.status_code == 422, resp.text
    assert resp.json()['detail']['error'] == 'store_bucket_refused'
    if key:
        assert key not in resp.text


# --- the allow list itself ------------------------------------------------------------------------


@pytest.mark.parametrize('key', ['', *STORE_KEYS])
def test_the_allow_list_refuses_every_key_of_the_store_bucket(key: str) -> None:
    config = S3Config.from_env()
    with pytest.raises(StoreBucketRefusedError):
        config.check(STORE_BUCKET, key)
    # Every caller that refuses a bucket outside the list refuses this one too.
    assert issubclass(StoreBucketRefusedError, S3NotAllowedError)
    config.check('imgs', key)


def test_a_local_store_names_no_bucket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # smoke: a local store names no bucket
    monkeypatch.setenv('OP_STORAGE_URL', 'file:///data/store')
    S3Config.from_env().check(STORE_BUCKET, PENDING)


# --- the routes ------------------------------------------------------------------------------------


@pytest.mark.parametrize('key', STORE_KEYS)
def test_ingest_by_object_key_refuses_the_store_bucket(
    ingested: list[list[ObjectRef]], key: str
) -> None:
    resp = _client().post(
        f'{SCOPED}/ingest/objects', json={'items': [{'bucket': STORE_BUCKET, 'key': key}]}
    )
    _assert_refused(resp, key)
    assert ingested == []


def test_the_same_key_in_another_bucket_goes_to_the_allow_list(
    monkeypatch: pytest.MonkeyPatch, ingested: list[list[ObjectRef]]
) -> None:
    client = _client()
    monkeypatch.setenv('OP_S3_ALLOWED', STORE_BUCKET)
    resp = client.post(
        f'{SCOPED}/ingest/objects', json={'items': [{'bucket': 'imgs', 'key': PENDING}]}
    )
    assert resp.status_code == 422, resp.text
    assert resp.json()['detail']['error'] == 's3_not_allowed'

    monkeypatch.setenv('OP_S3_ALLOWED', 'imgs')
    ok = client.post(
        f'{SCOPED}/ingest/objects', json={'items': [{'bucket': 'imgs', 'key': PENDING}]}
    )
    assert ok.status_code == 200, ok.text
    assert [(r.bucket, r.key) for r in ingested[0]] == [('imgs', PENDING)]


@pytest.mark.usefixtures('ingested')
@pytest.mark.parametrize('key', [ORIGINAL, PENDING])
def test_the_presigned_download_refuses_the_store_bucket(key: str) -> None:
    resp = _client().post(
        f'{SCOPED}/ingest/objects/presign',
        json={'source_identifier': f's3://{STORE_BUCKET}/{key}#etag=e'},
    )
    _assert_refused(resp, key)


@pytest.mark.usefixtures('ingested')
@pytest.mark.parametrize('prefix', ['', 'projects/', 'incoming/'])
def test_the_bulk_preview_refuses_the_store_bucket(prefix: str) -> None:
    resp = _client().post(
        f'{SCOPED}/ingest/bulk/preview', json={'s3': {'bucket': STORE_BUCKET, 'prefix': prefix}}
    )
    _assert_refused(resp)


def test_an_ingest_source_on_the_store_bucket_is_refused() -> None:
    with pytest.raises(HTTPException) as caught:
        check_definition(IngestSource(name='store', backend='s3', bucket=STORE_BUCKET))
    assert caught.value.status_code == 422
    detail = caught.value.detail
    assert isinstance(detail, dict)
    assert detail['error'] == 'store_bucket_refused'
    check_definition(IngestSource(name='photos', backend='s3', bucket='imgs'))
