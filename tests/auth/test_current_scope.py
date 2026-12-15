"""The ASGI scope of a request is readable downstream through ``current_scope``.

The SQL audit's capture plugin attributes a statement to its route from the request id and this
variable (``contextvars``, https://docs.python.org/3/library/contextvars.html: a Starlette
``BaseHTTPMiddleware`` runs the inner app in a task that copies the context).
"""

from __future__ import annotations

from typing import Any

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from src.core.request_path import current_scope, matched_template


@pytest.fixture
def client(world: object) -> TestClient:
    from src.app.factory import create_app

    return TestClient(create_app(), raise_server_exceptions=False)


def test_a_handler_and_its_dependencies_read_the_request_scope(client: TestClient) -> None:
    seen: dict[str, Any] = {}

    async def probe(request: Request) -> dict[str, bool]:
        seen['scope'] = current_scope.get()
        seen['request'] = request
        return {}

    assert isinstance(client.app, FastAPI)
    client.app.add_api_route('/_scope_probe/{thing}', probe, dependencies=[])
    client.get('/_scope_probe/7')
    scope = seen['scope']
    assert scope['path'] == '/_scope_probe/7'
    # Starlette fills scope['route'] at the router match, after the middleware set the variable
    assert matched_template(seen['request']) == '/_scope_probe/{thing}'
    assert scope.get('route') is not None


def test_the_variable_is_unset_outside_a_request() -> None:
    assert current_scope.get() is None
