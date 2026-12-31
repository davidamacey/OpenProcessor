"""MAX_FILE_SIZE_MB: 413 with the served cap, counted per file (#239)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from _full_app import full_app
from fastapi import Request
from fastapi.testclient import TestClient
from sqlalchemy.exc import TimeoutError as PoolTimeoutError

import src.core.upload_limits as limits
from src.app import factory


if TYPE_CHECKING:
    from collections.abc import Iterator

MIB = 1024 * 1024


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(
        limits,
        'get_settings',
        lambda: SimpleNamespace(max_file_size_mb=1, max_file_size_bytes=MIB),
    )
    monkeypatch.setattr(
        limits,
        'get_curation_config',
        lambda: SimpleNamespace(upload_max_bytes_per_request=4 * MIB),
    )
    return TestClient(full_app(), raise_server_exceptions=False)


async def _no_owner_pending() -> bool:
    return False


async def _signed_in(_request: Request) -> None:
    return None


def _jpeg(size: int) -> tuple[str, bytes, str]:
    return ('a.jpg', b'\xff' * size, 'image/jpeg')


def test_one_oversize_file_answers_413_with_the_cap(client: TestClient) -> None:
    resp = client.post('/detect', files={'image': _jpeg(MIB + 1)})
    assert resp.status_code == 413
    body = resp.json()
    assert body['detail'] == 'File too large. Maximum: 1MB'
    assert body['max_file_size_mb'] == 1
    assert body['request_id'] == resp.headers['X-Request-ID']


def test_an_oversize_body_that_is_not_a_form_answers_413_not_500(client: TestClient) -> None:
    resp = client.post('/detect', content=b'x' * (MIB + 1), headers={'content-type': 'text/plain'})
    assert resp.status_code == 413
    assert resp.json()['max_file_size_mb'] == 1


def test_the_cap_counts_each_file_not_the_whole_request(client: TestClient) -> None:
    files = [('images', _jpeg(MIB // 2 + 100)), ('images', _jpeg(MIB // 2 + 100))]
    resp = client.post('/detect/batch', files=files)  # 1.00 MiB + in total, 0.5 MiB each
    assert resp.status_code != 413


def test_a_later_file_in_a_multi_file_request_is_checked_too(client: TestClient) -> None:
    files = [('images', _jpeg(100)), ('images', _jpeg(MIB + 1))]
    resp = client.post('/detect/batch', files=files)
    assert resp.status_code == 413
    assert resp.json()['detail'] == 'File too large. Maximum: 1MB'


def test_a_multipart_body_past_the_largest_accepted_request_is_refused_early(
    client: TestClient,
) -> None:
    resp = client.post('/detect', files={'image': _jpeg(4 * MIB + 2 * MIB)})
    assert resp.status_code == 413


@pytest.mark.parametrize(
    ('path', 'field'),
    [
        ('/models/upload', 'file'),
        ('/curation/projects/default/datasets/uploads', 'file'),
        ('/curation/projects/default/library/music', 'file'),
    ],
)
def test_a_route_with_a_larger_cap_of_its_own_is_not_held_to_the_general_one(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, path: str, field: str
) -> None:
    """31 Dec 2026: a 130 MB model and a 300 MB dataset answered 413 "Maximum: 50MB", though the routes accept 500 MB
    and 2 GiB. The body here is over the general cap (1 MiB) and over the largest photo request (4 MiB)."""
    monkeypatch.setattr(limits, 'MODEL_MAX_MB', 8)
    monkeypatch.setenv('OP_DATASET_UPLOAD_MAX_BYTES', str(8 * MIB))
    monkeypatch.setattr(limits, 'MUSIC_MAX_BYTES', 8 * MIB)
    monkeypatch.setattr(factory, 'refuse_unsigned', _signed_in)
    resp = client.post(path, files={field: ('a.bin', b'\xff' * (6 * MIB), 'application/zip')})
    assert resp.status_code != 413, resp.text


@pytest.mark.parametrize('path', ['/models/upload', '/curation/projects/default/datasets/uploads'])
def test_a_route_with_its_own_cap_refuses_early_above_it_and_names_it(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    monkeypatch.setattr(limits, 'MODEL_MAX_MB', 8)
    monkeypatch.setenv('OP_DATASET_UPLOAD_MAX_BYTES', str(8 * MIB))
    resp = client.post(path, files={'file': ('a.bin', b'\xff' * (10 * MIB), 'application/zip')})
    assert resp.status_code == 413
    assert resp.json()['max_file_size_mb'] == 8


def test_the_own_caps_name_routes_that_exist() -> None:
    """A renamed route would fall back to the general cap without a word."""
    paths = [p for p, item in full_app().openapi()['paths'].items() if 'post' in item]
    for pattern in limits.OWN_CAPS:
        assert [p for p in paths if pattern.search(p)], pattern.pattern


def _chunks(size: int) -> Iterator[bytes]:
    yield b'--b\r\nContent-Disposition: form-data; name="file"; filename="a.bin"\r\n\r\n'
    yield b'\xff' * size
    yield b'\r\n--b--\r\n'


@pytest.fixture
def read(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """How often a form was read."""
    calls: list[int] = []
    parse = Request.form

    def counted(self: Request, **bounds: int) -> object:
        calls.append(1)
        return parse(self, **bounds)

    monkeypatch.setattr(Request, 'form', counted)
    return calls


@pytest.mark.parametrize(
    'path', ['/models/upload', '/curation/projects/default/datasets/uploads', '/detect/batch']
)
@pytest.mark.parametrize('length', ['declared', 'missing'])
def test_a_stranger_is_refused_before_a_body_larger_than_photos_is_read(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, read: list[int], path: str, length: str
) -> None:
    """FastAPI reads a form before the sign-in check, so a sender without an account could fill the disk: with the
    larger caps of datasets and models, with a `/batch` route (10 GiB), or with a body that states no length."""
    monkeypatch.setattr(limits, 'MODEL_MAX_MB', 8)
    monkeypatch.setenv('OP_DATASET_UPLOAD_MAX_BYTES', str(8 * MIB))
    monkeypatch.setattr('src.core.auth.credentials.owner_is_pending', _no_owner_pending)
    size = 6 * MIB if length == 'declared' else 1000
    body = b''.join(_chunks(size)) if length == 'declared' else _chunks(size)
    resp = client.post(
        path, content=body, headers={'content-type': 'multipart/form-data; boundary=b'}
    )
    assert resp.status_code == 401
    assert read == []


@pytest.mark.parametrize(
    'content_type',
    [
        'Multipart/Form-Data; boundary=b',
        'multipart/form-data ;boundary=b',
        'Application/X-WWW-Form-URLEncoded',
    ],
)
def test_the_spelling_of_the_form_type_does_not_pass_the_sender_check(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, read: list[int], content_type: str
) -> None:
    monkeypatch.setattr('src.core.auth.credentials.owner_is_pending', _no_owner_pending)
    resp = client.post(
        '/models/upload', content=_chunks(1000), headers={'content-type': content_type}
    )
    assert resp.status_code == 401
    assert read == []


def test_a_busy_database_is_told_before_the_form_is_read(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, read: list[int]
) -> None:
    async def busy() -> bool:
        raise PoolTimeoutError

    monkeypatch.setattr('src.core.auth._unsigned', busy)
    resp = client.post(
        '/models/upload',
        content=_chunks(10),
        headers={'content-type': 'multipart/form-data; boundary=b'},
    )
    assert (resp.status_code, resp.json()['code'], read) == (503, 'database_busy', [])
