"""Mount curation routers on a bare test app exactly as production does:
under ``/curation/projects/{project}``, binding the project per request.
Test URLs are therefore the production ones (``SCOPED`` + route path)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, FastAPI
from starlette.datastructures import State


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable


API = '/curation'
# The project every unit test binds (tests/conftest.py).
SCOPED = f'{API}/projects/default'


def mount_curation_routers(app: FastAPI, *routers: APIRouter) -> FastAPI:
    """Mount ``routers`` (default: every scoped curation router) plus the
    project exception handlers on ``app``, signed in as the owner (``_signed_in.sign_in``); return
    ``app``."""
    from _signed_in import sign_in

    from src.routers.curation._mounting import curation_scoped_routers, mount_curation
    from src.routers.curation._project_deps import install_project_exception_handlers

    chosen: Iterable[APIRouter] = routers or curation_scoped_routers()
    sign_in(app)
    mount_curation(app, api_prefix=API, global_router=APIRouter(), scoped_routers=list(chosen))
    install_project_exception_handlers(app)
    return app


_App = tuple[FastAPI, dict[Any, 'Callable[..., Any]']]
# An ``APIRouter`` is not hashable: the apps are keyed by the identity of their routers, which the
# entry keeps alive so an identity is never reused.
_APPS: dict[
    tuple[int, ...], tuple[tuple[APIRouter, ...], FastAPI, dict[Any, Callable[..., Any]]]
] = {}


def _once(
    key: tuple[int, ...], routers: tuple[APIRouter, ...], build: Callable[[], FastAPI]
) -> _App:
    if key not in _APPS:
        app = build()
        _APPS[key] = (routers, app, dict(app.exception_handlers))
    return _APPS[key][1:]


def _mounted(routers: tuple[APIRouter, ...]) -> _App:
    return _once(
        tuple(id(r) for r in routers), routers, lambda: mount_curation_routers(FastAPI(), *routers)
    )


def _reset(app: FastAPI, handlers: dict[Any, Callable[..., Any]]) -> FastAPI:
    app.dependency_overrides.clear()
    app.state = State()
    app.exception_handlers.clear()
    app.exception_handlers.update(handlers)
    app.middleware_stack = None
    return app


def shared_curation_app(*routers: APIRouter) -> FastAPI:
    """The one app of this process with ``routers`` mounted (see :func:`mount_curation_routers`), reset.

    FastAPI builds the state of every route of an app at its first request
    (``fastapi.routing._populate_api_route_state``), which was 87% of the time of a route test that made
    a new app. The app is built once per process and router set; each call returns it as a fresh one:
    no dependency override, an empty ``app.state``, the exception handlers it was mounted with and a
    middleware stack built from them (FastAPI, "Testing Dependencies with Overrides": reset the overrides
    by emptying the dict). A test that adds a route, middleware or handler, or whose subject is the
    mounting itself, keeps :func:`mount_curation_routers` on its own ``FastAPI()``."""
    return _reset(*_mounted(routers))


def shared_curation_app_with_global(global_router: APIRouter) -> FastAPI:
    """:func:`shared_curation_app` with every scoped router and the deployment-wide ``global_router`` beside them."""
    from _signed_in import sign_in

    from src.routers.curation._mounting import curation_scoped_routers, mount_curation
    from src.routers.curation._project_deps import install_project_exception_handlers

    def build() -> FastAPI:
        app = sign_in(FastAPI())
        mount_curation(
            app,
            api_prefix=API,
            global_router=global_router,
            scoped_routers=list(curation_scoped_routers()),
        )
        install_project_exception_handlers(app)
        return app

    return _reset(*_once((id(global_router), -1), (global_router,), build))


_OPENAPI: dict[tuple[int, ...], dict[str, Any]] = {}


def shared_openapi(*routers: APIRouter) -> dict[str, Any]:
    """The OpenAPI document of the app with ``routers`` mounted, built once per process; read it, never
    change it."""
    key = tuple(id(r) for r in routers)
    if key not in _OPENAPI:
        _OPENAPI[key] = _mounted(routers)[0].openapi()
    return _OPENAPI[key]


def mark_config_store_loaded() -> None:
    """The bound project's config store as a worker that loaded it and found
    nothing active (``loaded_at`` is in the future so ``ensure_fresh`` never
    reads the test's fake). For tests that ``reset_config_stores()`` themselves."""
    import dataclasses
    import time

    from src.services.config_store import get_config_store

    store = get_config_store()
    store.current = dataclasses.replace(store.current, loaded_at=time.monotonic() + 1e9)
