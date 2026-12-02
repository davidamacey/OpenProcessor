"""The suite's default sign-in (``tests/conftest.py``) and its opt-out marker."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.app.factory import create_app


def test_a_route_test_runs_signed_in_as_the_owner() -> None:
    client = TestClient(create_app(), raise_server_exceptions=False)
    assert client.get('/openapi.json').status_code == 200


@pytest.mark.real_auth
def test_a_real_auth_test_meets_authenticate() -> None:
    client = TestClient(create_app(), raise_server_exceptions=False)
    assert client.get('/openapi.json').status_code == 401
