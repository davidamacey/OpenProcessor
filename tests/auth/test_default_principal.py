"""The suite's default sign-in (``tests/conftest.py``) and its opt-out marker."""

from __future__ import annotations

import pytest
from _full_app import full_app, full_openapi
from fastapi.testclient import TestClient


def test_a_route_test_runs_signed_in_as_the_owner() -> None:
    app = full_app()
    app.openapi_schema = full_openapi()  # the sign-in is the subject, not the build of the document
    client = TestClient(app, raise_server_exceptions=False)
    assert client.get('/openapi.json').status_code == 200


@pytest.mark.real_auth
def test_a_real_auth_test_meets_authenticate() -> None:
    client = TestClient(full_app(), raise_server_exceptions=False)
    assert client.get('/openapi.json').status_code == 401
