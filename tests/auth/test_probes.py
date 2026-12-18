"""The probes answer with no credential; the routes that name internals do not (finding B1).

The compose healthcheck of ``api-py``, ``scripts/lib/api_ready.sh`` and Prometheus call ``/live``,
``/ready`` and ``/metrics`` anonymously; with sign-in on and these closed the stack would
not start. ``/health/pe_text`` shows internals and needs an admin.
"""

from __future__ import annotations

import pytest
from _full_app import full_app
from fastapi.testclient import TestClient

from src.domain.access import PROBE_ROUTES


pytestmark = pytest.mark.real_auth


@pytest.fixture
def client() -> TestClient:
    return TestClient(full_app(), raise_server_exceptions=False)


@pytest.mark.parametrize('path', PROBE_ROUTES)
def test_a_probe_answers_with_no_credential(client: TestClient, path: str) -> None:
    answer = client.get(path)
    assert answer.status_code not in (401, 403)


def test_live_answers_200(client: TestClient) -> None:
    assert client.get('/live').status_code == 200


@pytest.mark.parametrize('path', ['/health/pe_text', '/jobs', '/models/'])
def test_a_route_that_names_internals_needs_a_credential(client: TestClient, path: str) -> None:
    answer = client.get(path)
    assert answer.status_code == 401
    assert answer.json()['detail']['error'] == 'not_signed_in'


def test_the_api_document_needs_a_credential(client: TestClient) -> None:
    assert client.get('/openapi.json').status_code == 401
    assert client.get('/docs').status_code == 401


def test_the_docs_assets_are_public(client: TestClient) -> None:
    assert client.get('/docs-assets/favicon-32x32.png').status_code == 200


@pytest.mark.parametrize('path', PROBE_ROUTES)
def test_a_probe_with_a_credential_answers_while_the_database_is_down(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    """A probe looks at no credential: with the database stopped a key cannot be checked, and a caller that
    sends one (the live harness, a monitor with a key) still gets the probe's own answer, so ``/ready`` names
    the database instead of answering the ``database_unavailable`` of the key lookup."""
    from sqlalchemy.exc import OperationalError

    from src.services.accounts import credentials

    async def down(_secret: str) -> None:
        raise OperationalError('select', {}, OSError('connection refused'))

    monkeypatch.setattr(credentials, 'lookup_key', down)
    answer = client.get(path, headers={'authorization': 'Bearer op_abcd1234_' + '0' * 64})
    assert answer.status_code not in (401, 403)
    assert 'database_unavailable' not in answer.text
    if path == '/ready':
        assert 'services' in answer.json(), answer.text
