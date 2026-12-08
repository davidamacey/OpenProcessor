"""The owner principal every route test is signed in as (``tests/conftest.py``, ``_signed_in_as_owner``).

No ``from __future__ import annotations`` here: FastAPI reads ``request: Request`` from the real
annotation, and a string annotation that does not resolve in this module would make it a query
parameter (a 422 on every request).
"""

from collections.abc import AsyncIterator

from fastapi import Depends, FastAPI, Request

from src.core.auth import Principal
from src.db.session import system_actor
from src.domain.access import SCOPES


OWNER = Principal(
    kind='user',
    scopes=frozenset(SCOPES),
    user_key=1,
    role='admin',
    is_owner=True,
    session_key=1,
    auth_method='password',
    reauth_fresh=True,
)


async def as_owner(request: Request) -> AsyncIterator[None]:
    """Replaces ``authenticate``: the request acts as the install owner with every scope.

    Every transaction binds an actor (chapter 13 INTERFACE section 7), and a request made through
    ``TestClient`` starts in a fresh context, so the override binds it here as the real dependency does.
    The owner row of a test database is ``pending`` and the binding refuses a person who is not active,
    so the test principal acts as the system, as a script does."""
    request.state.principal = OWNER
    request.state.session_record = None
    with system_actor('test: signed in as the install owner'):
        yield


def sign_in(app: FastAPI) -> FastAPI:
    """A bare test app (no ``create_app``, so no ``authenticate``) signed in as the owner, as the real
    app's own dependency signs in every request: each request of it binds the actor ``as_owner`` binds.
    Call it before the routes are added: FastAPI copies the app's dependencies into each route as it is
    added (``APIRouter.add_api_route``)."""
    if app.routes and any(getattr(r, 'dependant', None) is not None for r in app.routes):
        msg = 'sign_in(app) must run before any route is added'
        raise RuntimeError(msg)
    if not any(d.dependency is as_owner for d in app.router.dependencies):
        app.router.dependencies.append(Depends(as_owner))
    return app
