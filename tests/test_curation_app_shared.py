"""The curation route tests share one built app per worker (``tests/_curation_app.py``).

FastAPI builds the state of every route of an app at its first request (``_populate_api_route_state``,
680 routes for the full curation app), which was 87% of a route test's time. A shared app is only safe
when a test that ran before cannot reach the one that runs after: these tests prove the reset
(overrides, ``app.state``, exception handlers) and that the route state is built once.
"""

from __future__ import annotations

from typing import Any

import pytest
from _curation_app import SCOPED, mount_curation_routers, shared_curation_app, shared_openapi
from _signed_in import as_owner
from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient


def _router() -> APIRouter:
    router = APIRouter()

    @router.get('/ping')
    async def ping() -> dict[str, bool]:
        return {'pong': True}

    return router


# One router object per test module: the app cache is keyed by it, so the first request of this
# app in the process is made by the test that counts it.
COUNTED = _router()
OTHER = _router()


def _refuse(_request: Request) -> None:
    raise HTTPException(status_code=418)


def test_one_app_per_router_set() -> None:
    first = shared_curation_app(OTHER)
    assert shared_curation_app(OTHER) is first
    assert shared_curation_app(COUNTED) is not first
    assert shared_curation_app() is shared_curation_app()
    assert shared_curation_app() is not first


def test_the_shared_app_is_mounted_as_a_fresh_one() -> None:
    shared = shared_curation_app(OTHER)
    fresh = mount_curation_routers(FastAPI(), OTHER)
    assert [type(r) for r in shared.routes] == [type(r) for r in fresh.routes]
    assert set(shared.exception_handlers) == set(fresh.exception_handlers)
    assert shared.router.dependencies[0].dependency is as_owner


def test_a_request_after_another_tests_changes_sees_none_of_them() -> None:
    app = shared_curation_app(COUNTED)
    mounted_handlers = dict(app.exception_handlers)
    # What a test before this one did to the app.
    app.dependency_overrides[as_owner] = _refuse
    app.state.leaked = 'from the first test'
    app.exception_handlers[KeyError] = lambda *_: None
    assert TestClient(app).get(f'{SCOPED}/ping').status_code == 418

    again = shared_curation_app(COUNTED)
    assert again is app
    assert again.dependency_overrides == {}
    assert not hasattr(again.state, 'leaked')
    assert again.exception_handlers == mounted_handlers
    # The second client has its own cookie jar and is signed in as the owner again.
    client = TestClient(again)
    assert client.cookies == {}
    response = client.get(f'{SCOPED}/ping')
    assert response.status_code == 200, response.text
    assert response.json() == {'pong': True}


def test_a_handler_a_test_adds_serves_its_request_and_is_gone_for_the_next() -> None:
    class RefusedError(Exception):
        pass

    router = _router()

    @router.get('/refused')
    async def refused() -> None:
        raise RefusedError

    app = shared_curation_app(router)
    app.exception_handler(RefusedError)(lambda *_: JSONResponse({'refused': True}, status_code=409))
    assert TestClient(app).get(f'{SCOPED}/refused').status_code == 409

    again = shared_curation_app(router)
    assert RefusedError not in again.exception_handlers
    with pytest.raises(RefusedError):
        TestClient(again).get(f'{SCOPED}/refused')


def test_the_second_clients_first_request_builds_no_route_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import routing

    calls: list[str] = []
    real: Any = routing._populate_api_route_state

    def counted(route: Any, path: str, *args: Any, **kwargs: Any) -> None:
        calls.append(path)
        real(route, path, *args, **kwargs)

    monkeypatch.setattr(routing, '_populate_api_route_state', counted)
    assert TestClient(shared_curation_app(COUNTED)).get(f'{SCOPED}/ping').status_code == 200
    calls.clear()
    assert TestClient(shared_curation_app(COUNTED)).get(f'{SCOPED}/ping').status_code == 200
    assert calls == []

    # The counter counts: a fresh app builds its state at its first request.
    fresh = mount_curation_routers(FastAPI(), COUNTED)
    assert TestClient(fresh).get(f'{SCOPED}/ping').status_code == 200
    assert calls


def test_the_openapi_document_is_built_once_and_equals_a_fresh_apps() -> None:
    document = shared_openapi(OTHER)
    assert shared_openapi(OTHER) is document
    assert document == mount_curation_routers(FastAPI(), OTHER).openapi()
