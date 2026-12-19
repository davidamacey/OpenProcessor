"""CORS allows the configured origin and the product's own loopback ports, nothing else (chapter 13,
INTERFACE section 13): an allow header with credentials for a page on a private address would make
every device on the LAN a cross-site request path for the session cookie."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.config.accounts import account_settings
from src.core.cors import add_cors


if TYPE_CHECKING:
    from collections.abc import Iterator

PUBLIC = 'https://photos.example.test:5184'


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv('OP_PUBLIC_URL', PUBLIC)
    monkeypatch.setenv('OP_EXTRA_ORIGINS', 'http://localhost:5173')
    monkeypatch.delenv('OP_LOOPBACK_PORTS', raising=False)
    account_settings.cache_clear()
    app = FastAPI()

    @app.get('/probe')
    def probe() -> dict[str, str]:
        return {'ok': 'yes'}

    add_cors(app)
    yield TestClient(app)
    account_settings.cache_clear()


def _allow(client: TestClient, origin: str) -> str | None:
    return client.get('/probe', headers={'origin': origin}).headers.get(
        'access-control-allow-origin'
    )


@pytest.mark.parametrize(
    'origin',
    [
        PUBLIC,
        'http://localhost:4603',
        'http://localhost:5184',
        'https://localhost:5184',
        'https://127.0.0.1:4603',
        'http://127.0.0.1:5184',
        'http://[::1]:4603',
        'http://localhost:5173',
    ],
)
def test_the_public_origin_the_products_loopback_ports_and_the_extra_origin_are_allowed(
    client: TestClient, origin: str
) -> None:
    assert _allow(client, origin) == origin
    assert (
        client.get('/probe', headers={'origin': origin}).headers['access-control-allow-credentials']
        == 'true'
    )


@pytest.mark.parametrize(
    'origin',
    [
        'http://192.168.1.20:5184',
        'http://192.168.1.20',
        'http://10.0.0.5:4603',
        'http://172.16.0.1:5184',
        'http://host.docker.internal:5184',
        'http://localhost:9999',
        'http://127.0.0.1:9999',
        'http://localhost',
        'https://localhost:9999',
        'https://localhost',
        'http://photos.example.test:5184',
        'https://photos.example.test',
        'https://evil.example.test',
        'null',
    ],
)
def test_a_private_address_an_unlisted_loopback_port_or_a_stranger_gets_no_allow_header(
    client: TestClient, origin: str
) -> None:
    assert _allow(client, origin) is None


def test_a_preflight_from_a_private_address_is_refused(client: TestClient) -> None:
    answer = client.options(
        '/probe',
        headers={'origin': 'http://192.168.1.20:5184', 'access-control-request-method': 'POST'},
    )
    assert answer.status_code == 400
    assert 'access-control-allow-origin' not in answer.headers
