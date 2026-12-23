"""A borrowed copy of the real app holds nothing a previous test left on it (``tests/_full_app.py``)."""

from __future__ import annotations

from typing import Any

import pytest
from _full_app import build_count, full_app, full_openapi
from fastapi import Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from fixtures.timeout_budgets import LONG_BUDGET_S

from src.app import factory
from src.config import get_settings
from src.core import auth


class _MarkerError(Exception):
    pass


async def _marker_handler(_request: Request, _exc: Exception) -> JSONResponse:
    return JSONResponse({'marker': True}, status_code=418)


def _leave_marks(app: Any) -> None:
    """Everything a test can do to an app without adding a route: an override, a state attribute, a handler."""

    async def _owner(request: Request) -> None:
        request.state.principal = None

    app.dependency_overrides[auth.authenticate] = _owner
    app.state.left_by_a_test = 'yes'
    app.exception_handlers[_MarkerError] = _marker_handler
    app.openapi()


def test_the_same_app_comes_back_with_no_mark_of_the_test_before() -> None:
    first = full_app()
    _leave_marks(first)

    second = full_app()

    assert second is first
    assert second.dependency_overrides == {}
    assert not hasattr(second.state, 'left_by_a_test')
    assert _MarkerError not in second.exception_handlers
    assert second.openapi_schema is None


@pytest.mark.real_auth
def test_a_request_after_another_tests_override_meets_the_real_sign_in() -> None:
    app = full_app()

    async def _signed_in(request: Request) -> None:
        request.state.principal = auth.Principal(kind='user', scopes=frozenset())

    app.dependency_overrides[auth.authenticate] = _signed_in
    assert TestClient(app, raise_server_exceptions=False).get('/models/').status_code != 401

    again = full_app()
    assert TestClient(again, raise_server_exceptions=False).get('/models/').status_code == 401


def test_the_second_borrower_pays_no_route_state_build(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi import routing

    full_app()
    TestClient(full_app(), raise_server_exceptions=False).get('/live')

    calls: list[object] = []
    real = routing._populate_api_route_state  # counted, not replaced

    def counted(*args: Any, **kw: Any) -> Any:
        calls.append(args)
        return real(*args, **kw)

    monkeypatch.setattr(routing, '_populate_api_route_state', counted)
    TestClient(full_app(), raise_server_exceptions=False).get('/live')

    assert calls == []


def test_an_app_given_a_route_is_never_handed_out_again() -> None:
    app = full_app()

    @app.get('/__a_test_added_this')
    def _added() -> dict[str, bool]:
        return {}

    fresh = full_app()

    assert fresh is not app
    assert all(getattr(r, 'path', '') != '/__a_test_added_this' for r in fresh.routes)


def test_a_new_value_of_a_build_input_is_a_new_app(monkeypatch: pytest.MonkeyPatch) -> None:
    before = full_app()

    async def _other_authenticate(request: Request) -> None:
        request.state.principal = None

    with monkeypatch.context() as inner:
        inner.setattr(factory, 'authenticate', _other_authenticate)
        other = full_app()

    assert other is not before
    assert full_app() is before


def test_the_settings_object_the_app_captured_is_the_one_a_test_reads() -> None:
    app = full_app()
    assert app.version == get_settings().api_version
    assert build_count() >= 1


# two builds of the document: 35 s of CPU on an idle core, over the 120 s default when the workers share cores
@pytest.mark.timeout(LONG_BUDGET_S)
def test_the_shared_openapi_document_equals_a_fresh_builds_and_is_a_copy() -> None:
    from src.app.factory import create_app

    document = full_openapi()
    assert document == create_app().openapi()

    document['paths'].clear()
    assert full_openapi()['paths']
