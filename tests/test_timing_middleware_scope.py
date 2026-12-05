"""The timing middleware injects ``total_time_ms`` and ``request_id`` into core
inference JSON bodies only; curation has its own serializer and wire names. The
``X-Process-Time`` header goes to a signed-in person or key only: on an answer to a stranger or a
link visitor it would vary with the work behind it (P15-10: a share's 404 took longer than another's)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from fastapi import Request
from fastapi.testclient import TestClient

from src.app.factory import create_app
from src.core.auth import Principal


if TYPE_CHECKING:
    from src.core.auth import PrincipalKind


def _acting_as(kind: PrincipalKind | None):
    def dependency(request: Request) -> None:
        request.state.principal = None if kind is None else Principal(kind=kind, scopes=frozenset())

    return dependency


@pytest.fixture
def client() -> TestClient:
    application = create_app()

    @application.get('/curation/probe/ingest')
    async def _curation(request: Request) -> dict[str, int]:
        _acting_as('user')(request)
        return {'a': 1}

    @application.get('/curation/probe/stranger')
    async def _stranger(request: Request) -> dict[str, int]:
        _acting_as(None)(request)
        return {'a': 1}

    @application.get('/curation/probe/link')
    async def _link(request: Request) -> dict[str, int]:
        _acting_as('link')(request)
        return {'a': 1}

    @application.get('/detect/probe')
    async def _core(request: Request) -> dict[str, int]:
        _acting_as('user')(request)
        return {'a': 1}

    @application.get('/v1/detect/probe')
    async def _core_v1(request: Request) -> dict[str, int]:
        _acting_as('user')(request)
        return {'a': 1}

    @application.get('/detect/stranger')
    async def _core_stranger(request: Request) -> dict[str, int]:
        _acting_as(None)(request)
        return {'a': 1}

    return TestClient(application, raise_server_exceptions=False)


def test_curation_body_is_not_rewritten(client: TestClient) -> None:
    r = client.get('/curation/probe/ingest')

    assert r.json() == {'a': 1}
    assert 'X-Process-Time' in r.headers


@pytest.mark.parametrize(
    'path',
    ['/curation/probe/stranger', '/curation/probe/link', '/detect/stranger', '/nothing/here'],
)
def test_a_stranger_or_a_link_visitor_gets_no_timing_header(client: TestClient, path: str) -> None:
    r = client.get(path)

    assert 'X-Process-Time' not in r.headers


@pytest.mark.parametrize('path', ['/detect/probe', '/v1/detect/probe'])
def test_core_inference_body_keeps_timing_keys(client: TestClient, path: str) -> None:
    r = client.get(path)
    body = r.json()

    assert body['a'] == 1
    assert 'total_time_ms' in body
    assert 'request_id' in body
    assert len(r.headers.get_list('x-process-time')) == 1
