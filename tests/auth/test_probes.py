"""The probes answer with no credential; the routes that name internals do not (finding B1).

The compose healthcheck of ``api-py``, ``scripts/lib/api_ready.sh`` and Prometheus call ``/live``,
``/ready``, ``/health`` and ``/metrics`` anonymously; with sign-in on and these closed the stack would
not start. ``/health/pe_text`` and ``/connection_pool_info`` show internals and need an admin.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.app.factory import create_app
from src.domain.access import PROBE_ROUTES


pytestmark = pytest.mark.real_auth


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app(), raise_server_exceptions=False)


@pytest.mark.parametrize('path', PROBE_ROUTES)
def test_a_probe_answers_with_no_credential(client: TestClient, path: str) -> None:
    answer = client.get(path)
    assert answer.status_code not in (401, 403)


def test_live_answers_200(client: TestClient) -> None:
    assert client.get('/live').status_code == 200


@pytest.mark.parametrize('path', ['/health/pe_text', '/connection_pool_info', '/jobs', '/models/'])
def test_a_route_that_names_internals_needs_a_credential(client: TestClient, path: str) -> None:
    answer = client.get(path)
    assert answer.status_code == 401
    assert answer.json()['detail']['error'] == 'not_signed_in'


def test_the_api_document_needs_a_credential(client: TestClient) -> None:
    assert client.get('/openapi.json').status_code == 401
    assert client.get('/docs').status_code == 401


def test_the_docs_assets_are_public(client: TestClient) -> None:
    assert client.get('/docs-assets/favicon-32x32.png').status_code == 200
