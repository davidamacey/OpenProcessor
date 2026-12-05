"""A refusal on a share route is never cached: the share 404 carried no ``Cache-Control`` while every
other share answer said ``no-store`` (P15-11). A 404 is cacheable by default (RFC 9111 section 4.2.2)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.app.factory import create_app
from src.services.accounts import AccountRefusalError
from src.services.sharing import refusals


@pytest.fixture
def client() -> TestClient:
    application = create_app()

    @application.get('/curation/s/probe/rejected')
    async def _rejected() -> None:
        raise refusals.not_found('probe')

    @application.get('/curation/s/probe/refused')
    async def _refused() -> None:
        raise AccountRefusalError(403, 'csrf_origin_mismatch')

    @application.get('/curation/shared/albums/x')
    async def _shared_album() -> None:
        raise refusals.not_found('probe')

    @application.get('/curation/projects/probe/rejected')
    async def _library() -> None:
        raise refusals.not_found('probe')

    return TestClient(application, raise_server_exceptions=False)


@pytest.mark.parametrize(
    'path',
    [
        '/curation/s/probe/rejected',
        '/curation/s/probe/refused',
        '/curation/shared/albums/x',
    ],
)
def test_a_refusal_under_the_share_routes_is_no_store(client: TestClient, path: str) -> None:
    r = client.get(path)

    assert r.status_code in (403, 404)
    assert r.headers['cache-control'] == 'no-store'


def test_a_refusal_elsewhere_is_left_as_it_was(client: TestClient) -> None:
    r = client.get('/curation/projects/probe/rejected')

    assert r.status_code == 404
    assert 'cache-control' not in r.headers
