"""Direct upload into the store's bucket: the sign route and the refusal of the store's own
``incoming/`` prefix on ``/ingest/objects``.

Signing needs no network, so the POST policies and part URLs are botocore's real ones; only the
one store call (``create_multipart_upload``) is a ``Stubber`` response.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import re
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlsplit

import pytest
from _curation_app import SCOPED, curation_test_app
from botocore.stub import ANY, Stubber
from fastapi.testclient import TestClient

from src.clients.s3_client import make_s3_client
from src.config.storage import store_s3_settings
from src.routers.curation import ingest_objects as ingest_objects_route
from src.routers.curation._common import _registry_dep, router
from src.services.curation import direct_upload as service
from src.services.curation.object_ingest import ObjectIngestOutcome


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from src.services.curation.bulk_ingest.object_store import ObjectRef

OBJECTS_URL = f'{SCOPED}/ingest/objects'
SIGN_URL = f'{SCOPED}/uploads/direct'
CONFIG_URL = f'{SCOPED}/ingest/config'
STORE_BUCKET = 'photos'
STORE_ENDPOINT = 'https://s3.internal.test'
PUBLIC_ENDPOINT = 'https://photos-upload.example.test'
KEY_ID = 'AKIDEXAMPLEDIRECT'
SECRET = 'secret-value-that-never-leaves-the-server'
MIB = 1024 * 1024
MULTIPART_ID = 'multipart-0001'


@pytest.fixture
def bucket_store(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv('OP_STORAGE_URL', f's3://{STORE_BUCKET}')
    monkeypatch.setenv('OP_STORAGE_SCRATCH_ROOT', str(tmp_path / 'scratch'))
    monkeypatch.setenv('OP_STORAGE_S3_ENDPOINT', STORE_ENDPOINT)
    key_id, secret = tmp_path / 'key_id', tmp_path / 'secret'
    key_id.write_text(KEY_ID)
    secret.write_text(SECRET)
    monkeypatch.setenv('OP_STORAGE_S3_ACCESS_KEY_ID_FILE', str(key_id))
    monkeypatch.setenv('OP_STORAGE_S3_SECRET_ACCESS_KEY_FILE', str(secret))
    for name in ('OP_UPLOAD_DIRECT', 'OP_STORAGE_S3_PUBLIC_ENDPOINT', 'OP_S3_MAX_OBJECT_MB'):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def direct_on(bucket_store: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_UPLOAD_DIRECT', 'true')
    monkeypatch.setenv('OP_STORAGE_S3_PUBLIC_ENDPOINT', PUBLIC_ENDPOINT)


@pytest.fixture
def curation_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Re-read the curation settings after a test sets an ``OP_UPLOAD_*`` limit."""
    import src.config.curation_accessors as accessors

    monkeypatch.setattr(accessors, '_default_curation_config', None)
    yield
    accessors._default_curation_config = None


@pytest.fixture
def store_calls(monkeypatch: pytest.MonkeyPatch) -> Iterator[Stubber]:
    """The store's own client, stubbed: it answers ``create_multipart_upload`` only."""
    client = make_s3_client(
        endpoint_url=STORE_ENDPOINT,
        region='us-east-1',
        path_style=True,
        pool=1,
        access_key_id=KEY_ID,
        secret_access_key=SECRET,
    )
    monkeypatch.setattr(service, 's3_client_for', lambda _settings: client)
    with Stubber(client) as stubber:
        yield stubber


@pytest.fixture
def signed_params(direct_on: None, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """The parameters of each part URL the real signing client signs."""
    service._public_client.cache_clear()
    signer = service._public_client(os.getpid(), store_s3_settings(), PUBLIC_ENDPOINT)
    real = signer.generate_presigned_url
    seen: list[dict[str, Any]] = []

    def recording(method: str, Params: dict[str, Any], ExpiresIn: int) -> str:
        seen.append({'method': method, 'expires': ExpiresIn, **Params})
        return str(real(method, Params=Params, ExpiresIn=ExpiresIn))

    monkeypatch.setattr(signer, 'generate_presigned_url', recording)
    return seen


def _sign_client() -> TestClient:
    return TestClient(curation_test_app(router))


def _file(name: str = 'a.JPG', size: int = 10 * MIB, content_type: str = 'image/jpeg') -> dict:
    return {'name': name, 'size': size, 'content_type': content_type}


def _sign(*files: dict[str, Any]) -> Any:
    return _sign_client().post(SIGN_URL, json={'files': list(files)})


def _expect_multipart(stubber: Stubber) -> None:
    stubber.add_response(
        'create_multipart_upload',
        {'Bucket': STORE_BUCKET, 'Key': 'k', 'UploadId': MULTIPART_ID},
        {'Bucket': STORE_BUCKET, 'Key': ANY, 'ContentType': 'image/jpeg'},
    )


def _policy(fields: dict[str, str]) -> dict[str, Any]:
    policy: dict[str, Any] = json.loads(base64.b64decode(fields['policy']))
    return policy


# --- sign: refusals ----------------------------------------------------------------------------


@pytest.mark.usefixtures('bucket_store')
def test_sign_is_off_until_switched_on() -> None:
    resp = _sign(_file())
    assert resp.status_code == 409, resp.text
    assert resp.json()['detail']['error'] == 'direct_upload_off'


def test_sign_is_off_with_a_local_store(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_STORAGE_URL', 'file:///data/store')
    monkeypatch.setenv('OP_UPLOAD_DIRECT', 'true')
    resp = _sign(_file())
    assert resp.status_code == 409, resp.text
    assert resp.json()['detail']['error'] == 'direct_upload_off'


@pytest.mark.usefixtures('direct_on', 'store_calls')
@pytest.mark.parametrize('name', ['notes.txt', 'no_extension', 'photo.jpg.exe'])
def test_sign_refuses_an_extension_the_upload_route_refuses(name: str) -> None:
    resp = _sign(_file(), _file(name=name))
    assert resp.status_code == 422, resp.text
    assert resp.json()['detail']['error'] == 'invalid_request'
    assert 'file 1' in resp.json()['detail']['message']


@pytest.mark.usefixtures('direct_on', 'store_calls')
def test_sign_refuses_a_file_over_the_object_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_S3_MAX_OBJECT_MB', '1')
    assert _sign(_file(size=MIB)).status_code == 200
    resp = _sign(_file(size=MIB + 1))
    assert resp.status_code == 422, resp.text
    assert resp.json()['detail']['error'] == 'upload_too_large'


@pytest.mark.usefixtures('direct_on', 'store_calls', 'curation_env')
def test_sign_refuses_too_many_files(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_UPLOAD_MAX_IMAGES_PER_REQUEST', '2')
    resp = _sign(_file(), _file(), _file())
    assert resp.status_code == 422, resp.text
    assert resp.json()['detail']['error'] == 'upload_too_large'


@pytest.mark.usefixtures('direct_on', 'store_calls', 'curation_env')
def test_sign_refuses_a_total_over_the_request_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_UPLOAD_MAX_BYTES_PER_REQUEST', str(15 * MIB))
    resp = _sign(_file(size=8 * MIB), _file(size=8 * MIB))
    assert resp.status_code == 422, resp.text
    assert resp.json()['detail']['error'] == 'upload_too_large'


@pytest.mark.usefixtures('direct_on', 'store_calls')
@pytest.mark.parametrize(
    'bad',
    [
        {'size': 0},
        {'content_type': ''},
        {'content_type': 'image/jpeg\r\nx-amz-acl: public-read'},
        {'key': 'projects/1/originals/aa/x'},
    ],
)
def test_sign_refuses_a_malformed_file(bad: dict[str, Any]) -> None:
    resp = _sign({**_file(), **bad})
    assert resp.status_code == 422, resp.text


# --- sign: the signed requests ------------------------------------------------------------------


@pytest.mark.usefixtures('direct_on')
def test_a_small_file_is_one_post_whose_policy_pins_key_size_and_type(
    store_calls: Stubber,
) -> None:
    resp = _sign(_file(size=10 * MIB))
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert re.fullmatch(r'[0-9a-f]{32}', body['upload_id'])
    [answer] = body['files']
    key = f'incoming/default/{body["upload_id"]}/0.jpg'
    assert answer['index'] == 0
    assert answer['key'] == key
    fields = answer['post']['fields']
    assert fields['key'] == key
    assert fields['Content-Type'] == 'image/jpeg'
    policy = _policy(fields)
    signing = [c for c in policy['conditions'] if isinstance(c, dict) and 'x-amz-' in next(iter(c))]
    pinned = [c for c in policy['conditions'] if c not in signing]
    assert sorted(map(json.dumps, pinned)) == sorted(
        map(
            json.dumps,
            [
                {'bucket': STORE_BUCKET},
                {'key': key},
                ['content-length-range', 1, 10 * MIB],
                {'Content-Type': 'image/jpeg'},
            ],
        )
    )
    assert sorted(next(iter(c)) for c in signing) == [
        'x-amz-algorithm',
        'x-amz-credential',
        'x-amz-date',
    ]
    # Every form field the browser sends is pinned by a condition or is the signature itself.
    assert set(fields) == {
        'key',
        'Content-Type',
        'policy',
        'x-amz-algorithm',
        'x-amz-credential',
        'x-amz-date',
        'x-amz-signature',
    }
    expires = datetime.fromisoformat(policy['expiration'])
    served = datetime.fromisoformat(body['expires_at'])
    assert 0 <= (expires - served).total_seconds() <= 5
    assert 895 <= (expires - datetime.now(UTC)).total_seconds() <= 900
    assert urlsplit(answer['post']['url']).netloc == urlsplit(PUBLIC_ENDPOINT).netloc
    assert SECRET not in resp.text
    store_calls.assert_no_pending_responses()


def test_a_large_file_is_a_multipart_upload_with_one_signed_url_per_part(
    store_calls: Stubber, signed_params: list[dict[str, Any]]
) -> None:
    _expect_multipart(store_calls)
    resp = _sign(_file(size=10 * MIB), _file(name='b.jpeg', size=100 * MIB))
    assert resp.status_code == 200, resp.text
    body = resp.json()
    post, multipart = body['files']
    assert 'post' in post
    assert multipart['index'] == 1
    assert multipart['key'] == f'incoming/default/{body["upload_id"]}/1.jpeg'
    assert multipart['multipart_id'] == MULTIPART_ID
    assert multipart['part_size'] == 16 * MIB
    assert [p['number'] for p in multipart['parts']] == [1, 2, 3, 4, 5, 6, 7]
    for part in multipart['parts']:
        url = urlsplit(part['url'])
        query = parse_qs(url.query)
        assert url.netloc == urlsplit(PUBLIC_ENDPOINT).netloc
        assert url.path == f'/{STORE_BUCKET}/{multipart["key"]}'
        assert query['uploadId'] == [MULTIPART_ID]
        assert query['partNumber'] == [str(part['number'])]
        assert query['X-Amz-Expires'] == ['900']
        # The length is a signed header: a part of any other size fails its signature.
        assert query['X-Amz-SignedHeaders'] == ['content-length;host']
    assert [p['ContentLength'] for p in signed_params] == [16 * MIB] * 6 + [4 * MIB]
    assert {(p['method'], p['Key'], p['expires']) for p in signed_params} == {
        ('upload_part', multipart['key'], 900)
    }
    assert SECRET not in resp.text
    store_calls.assert_no_pending_responses()


@pytest.mark.usefixtures('direct_on')
def test_a_store_that_refuses_the_multipart_upload_is_a_502_naming_no_key(
    store_calls: Stubber, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    store_calls.add_client_error(
        'create_multipart_upload', 'AccessDenied', 'denied', http_status_code=403
    )
    resp = _sign(_file(size=100 * MIB))
    assert resp.status_code == 502, resp.text
    assert 'incoming/' not in resp.text
    assert 'incoming/' not in caplog.text


def test_signing_logs_no_url_field_or_key(
    store_calls: Stubber,
    signed_params: list[dict[str, Any]],
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    caplog.set_level(logging.DEBUG)
    _expect_multipart(store_calls)
    resp = _sign(_file(size=MIB), _file(size=100 * MIB))
    assert resp.status_code == 200, resp.text
    post, multipart = resp.json()['files']
    secrets = [
        post['key'],
        multipart['key'],
        post['post']['url'],
        *post['post']['fields'].values(),
        *(p['url'] for p in multipart['parts']),
        *(parse_qs(urlsplit(p['url']).query)['X-Amz-Signature'][0] for p in multipart['parts']),
        resp.json()['upload_id'],
    ]
    logged = caplog.text + capsys.readouterr().out
    assert 'direct_upload_signed' in logged
    leaked = [s for s in secrets if s in logged]
    assert leaked == []


# --- the served flag and the signing client -----------------------------------------------------


@pytest.mark.usefixtures('bucket_store')
def test_the_upload_config_serves_whether_direct_upload_signs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _sign_client()
    assert client.get(CONFIG_URL).json()['upload']['direct'] is False
    monkeypatch.setenv('OP_UPLOAD_DIRECT', 'true')
    assert client.get(CONFIG_URL).json()['upload']['direct'] is True
    monkeypatch.setenv('OP_STORAGE_URL', 'file:///data/store')
    assert client.get(CONFIG_URL).json()['upload']['direct'] is False


@pytest.mark.usefixtures('bucket_store')
def test_without_a_public_endpoint_the_store_client_signs() -> None:
    settings = store_s3_settings()
    assert service._signing_client(settings, settings.endpoint_url) is service.s3_client_for(
        settings
    )
    public = service._signing_client(settings, PUBLIC_ENDPOINT)
    assert public.meta.endpoint_url == PUBLIC_ENDPOINT
    assert public is not service.s3_client_for(settings)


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
