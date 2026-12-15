"""One built copy of the real app per worker, reset before each test that borrows it.

``create_app()`` is cheap; the first request to a new app is not: FastAPI builds the state of every route
at that request (``fastapi.routing._populate_api_route_state``, 680 routes), about 2.5 s a test.
The sign-in tests and the other full-app tests built a new app per test and paid it each time.

What a borrowed app is, and is not (pytest "How to use fixtures", scope; FastAPI "Testing Dependencies
with Overrides": ``dependency_overrides`` is a plain ``dict``, reset by emptying it):

- It is the app ``create_app()`` returns, built once per distinct *build input*. Four inputs are read when
  the app is built and nowhere later: the ``authenticate`` the factory holds (the suite replaces it, see
  ``tests/conftest.py`` ``_signed_in_as_owner``), the cached ``Settings`` object (its version and slow-request
  threshold are captured by the timing middleware), the CORS origins, and the routes. A new value of any
  of them is a new app; the old one stays for the tests that built it.
- Everything a test can change on it afterwards is put back before the next borrow: dependency overrides,
  ``app.state``, exception handlers and the cached OpenAPI document. A test that adds a route or middleware,
  or whose subject is the build (its middleware order, its lifespan, its settings at build), keeps its own
  ``create_app()``: a borrowed app whose routes or middleware changed is dropped and rebuilt rather than
  trusted, so the mistake costs time, never a wrong answer.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.app import factory
from src.config import get_settings
from src.config.accounts import account_settings


if TYPE_CHECKING:
    from fastapi import FastAPI


@dataclass
class _Built:
    """An app and what it held right after ``create_app()`` returned."""

    app: FastAPI
    authenticate: Any
    settings: Any
    origins: tuple[str, ...]
    overrides: dict[Any, Any]
    state: dict[str, Any]
    handlers: dict[Any, Any]
    routes: int
    middleware: int
    openapi: Any = field(default=None)
    document: dict[str, Any] | None = field(default=None)

    @classmethod
    def build(cls) -> _Built:
        app = factory.create_app()
        return cls(
            app=app,
            authenticate=factory.authenticate,
            settings=get_settings(),
            origins=tuple(account_settings().allowed_origins()),
            overrides=dict(app.dependency_overrides),
            state=dict(app.state._state),  # Starlette keeps ``State`` in this dict
            handlers=dict(app.exception_handlers),
            routes=len(app.router.routes),
            middleware=len(app.user_middleware),
            openapi=app.openapi_schema,
        )

    def matches_inputs(self) -> bool:
        return (
            self.authenticate is factory.authenticate
            and self.settings is get_settings()
            and self.origins == tuple(account_settings().allowed_origins())
        )

    def is_unchanged(self) -> bool:
        return (
            len(self.app.router.routes) == self.routes
            and len(self.app.user_middleware) == self.middleware
        )

    def reset(self) -> None:
        self.app.dependency_overrides.clear()
        self.app.dependency_overrides.update(self.overrides)
        self.app.state._state.clear()  # see build()
        self.app.state._state.update(self.state)
        self.app.exception_handlers.clear()
        self.app.exception_handlers.update(self.handlers)
        self.app.openapi_schema = self.openapi


_BUILT: list[_Built] = []


def _borrow() -> _Built:
    for built in _BUILT:
        if built.matches_inputs():
            if built.is_unchanged():
                built.reset()
                return built
            _BUILT.remove(built)
            break
    built = _Built.build()
    _BUILT.append(built)
    return built


def full_app() -> FastAPI:
    """The real app for the current build inputs, as ``create_app()`` left it.

    Per process, never shared across processes: pytest-xdist workers each hold their own copy.
    """
    return _borrow().app


def full_openapi() -> dict[str, Any]:
    """A copy of the OpenAPI document of the real app (the build of it costs seconds, once per worker).

    The document depends on the routes alone, which ``_borrow`` holds fixed, so it is the document
    a fresh ``create_app().openapi()`` gives; a copy, so a test that edits it edits nothing shared.
    """
    built = _borrow()
    if built.document is None:
        built.document = built.app.openapi()
    built.app.openapi_schema = built.openapi
    return copy.deepcopy(built.document)


def build_count() -> int:
    """How many apps this process holds (the isolation test reads it)."""
    return len(_BUILT)
