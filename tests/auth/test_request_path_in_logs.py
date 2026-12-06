"""A log event that names a request path names the route template, never the raw path.

The setup token of ``POST /curation/auth/setup/{token}/password`` sits in the URL path; the
``slow_request`` warning logged it (gate op-gate34, finding P1; OWASP Logging Cheat Sheet, "Data
to exclude": access tokens and other secrets).
"""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import Any

import pytest
import structlog
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from src.config import get_settings
from src.core.request_path import UNMATCHED, logged_path


TOKEN = 'setuptoken-' + 'xy' * 20


@pytest.fixture
def client(world: object) -> TestClient:
    from src.app.factory import create_app

    return TestClient(create_app(), raise_server_exceptions=False)


def _events(client: TestClient, method: str, path: str) -> list[MutableMapping[str, Any]]:
    with structlog.testing.capture_logs() as captured:
        client.request(method, path, json={'password': 'x'})
    return captured


def test_the_slow_request_event_names_the_template_not_the_token(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(get_settings(), 'slow_request_threshold_ms', -1)
    events = _events(client, 'POST', f'/curation/auth/setup/{TOKEN}/password')
    slow = [e for e in events if e['event'] == 'slow_request']
    assert slow, events
    assert slow[0]['path'] == '/curation/auth/setup/{token}/password'
    assert TOKEN not in repr(events)


def test_a_path_no_route_matched_is_not_logged_raw(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(get_settings(), 'slow_request_threshold_ms', -1)
    events = _events(client, 'GET', f'/nothing/{TOKEN}')
    assert TOKEN not in repr(events)
    assert [e['path'] for e in events if e['event'] == 'slow_request'] == [UNMATCHED]


def test_logged_path_reads_the_matched_route_of_the_scope() -> None:
    app = FastAPI()

    @app.get('/a/{secret}/b')
    async def _route(secret: str, request: Request) -> dict[str, str]:
        return {'path': logged_path(request)}

    assert TestClient(app).get('/a/hush/b').json() == {'path': '/a/{secret}/b'}
