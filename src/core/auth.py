"""Every request has a principal, or is one of the few public routes (chapter 13, INTERFACE section 6).

``authenticate`` is the one global dependency of the app. It is ``async def``: a sync dependency
runs in a thread and a context variable it sets never reaches the endpoint (the same rule as
``bind_path_project``). It finds the route's class in ``ROUTE_ACCESS``; a public route proceeds; any
other route needs a credential, and with none it answers 401 ``not_signed_in``. The helper
dependencies (``require_admin``, ``require_scope``, ``require_session``, ``require_reauth``) read
the principal it set on ``request.state``.

FastAPI runs an app-level dependency before the router and route dependencies, and it does not run
for a path that matches no route, ``/openapi.json`` (the factory serves its own, behind this
dependency) or a mounted static app (``docs/research/accounts_libraries.md`` section 9, read with
https://fastapi.tiangolo.com/tutorial/dependencies/global-dependencies/).
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Literal

from fastapi import Depends, Request
from fastapi.responses import JSONResponse
from fastapi.routing import iter_route_contexts

from src.core.client_ip import refresh_trusted_fronts
from src.domain.access import SESSION_COOKIE
from src.domain.account_words import ACCOUNT_REFUSALS
from src.schemas.curation.config_common import error_body
from src.services.accounts import AccountRefusalError


if TYPE_CHECKING:
    from collections.abc import Callable

    from fastapi import FastAPI

    from src.domain.access import Role, RouteClass

logger = logging.getLogger(__name__)

PrincipalKind = Literal['user', 'job', 'service']


@dataclass(frozen=True, slots=True)
class Principal:
    """Who a request acts as: a person (a cookie session or a key), a job's key or a service's key."""

    kind: PrincipalKind
    scopes: frozenset[str]
    user_key: int | None = None
    user_id: uuid.UUID | None = None
    role: Role | None = None
    is_owner: bool = False
    session_key: int | None = None
    session_id: uuid.UUID | None = None
    api_key_key: int | None = None
    api_key_id: uuid.UUID | None = None
    service_name: str | None = None
    project_id: uuid.UUID | None = None
    auth_method: str | None = None
    reauth_fresh: bool = False
    elevated: bool = False

    @property
    def is_admin(self) -> bool:
        """A person with the admin role who holds the admin scope (a key may hold fewer scopes)."""
        return self.role == 'admin' and 'admin' in self.scopes

    @property
    def is_session(self) -> bool:
        """Signed in with a cookie session, not a key."""
        return self.kind == 'user' and self.session_key is not None


def refusal_response(exc: AccountRefusalError) -> JSONResponse:
    """The answer to a refusal: its status, the served sentence and, when asked, the cleared cookie."""
    response = JSONResponse(
        status_code=exc.status,
        content={'detail': error_body(exc.code, ACCOUNT_REFUSALS[exc.code])},
    )
    if exc.retry_after is not None:
        response.headers['Retry-After'] = str(exc.retry_after)
    if exc.clear_cookie:
        clear_session_cookie(response)
    return response


def clear_session_cookie(response: JSONResponse) -> None:
    """Delete the session cookie with the attributes it was set with (a browser matches on them)."""
    response.delete_cookie(SESSION_COOKIE, path='/', secure=True, httponly=True, samesite='lax')


@dataclass(frozen=True, slots=True)
class AccessRules:
    """The route table, handed in by the factory: ``src.routers._access`` is a router-layer module
    and ``src/core`` may not import ``src.routers`` (``scripts/codegen/check_layering.py``)."""

    route_class: Callable[[str, str], RouteClass | None]
    required_scope: Callable[[RouteClass, str, str], str | None]


def install_account_access(app: FastAPI, rules: AccessRules) -> None:
    """Hand the app its route table and answer :class:`AccountRefusalError` from a service or a
    dependency. An app without the table treats every route as ``admin`` (closed)."""
    app.state.access_rules = rules

    async def handler(_request: Request, exc: Exception) -> JSONResponse:
        assert isinstance(exc, AccountRefusalError)
        return refusal_response(exc)

    app.add_exception_handler(AccountRefusalError, handler)


def _template_index(app: FastAPI) -> dict[int, str]:
    """Route object to its full path template (``route.path`` of an included router is relative)."""
    index: dict[int, str] | None = getattr(app.state, 'route_templates', None)
    if index is None:
        index = {
            id(ctx.original_route): ctx.path for ctx in iter_route_contexts(app.routes) if ctx.path
        }
        app.state.route_templates = index
    return index


def request_class(request: Request) -> tuple[RouteClass, str]:
    """The class and path template of the route that matched. A route nobody classified is
    ``admin``: closed, never open (the walk test fails on it before it ships)."""
    template = _template_index(request.app).get(id(request.scope.get('route')), request.url.path)
    rules: AccessRules | None = getattr(request.app.state, 'access_rules', None)
    klass = None if rules is None else rules.route_class(request.method, template)
    if klass is None:
        logger.error('unclassified_route method=%s path=%s', request.method, template)
        return 'admin', template
    return klass, template


async def authenticate(request: Request) -> None:
    """Find who is calling and set ``request.state.principal`` (``None`` on a public route)."""
    request.state.principal = None
    await refresh_trusted_fronts()
    klass, _template = request_class(request)
    if klass == 'public':
        return
    raise AccountRefusalError(401, 'not_signed_in')


def current_principal(request: Request) -> Principal:
    """The principal ``authenticate`` set; 401 when the request has none."""
    principal: Principal | None = getattr(request.state, 'principal', None)
    if principal is None:
        raise AccountRefusalError(401, 'not_signed_in')
    return principal


PrincipalDep = Annotated[Principal, Depends(current_principal)]


def require_admin(principal: PrincipalDep) -> Principal:
    """403 ``admin_required`` unless the principal is an admin holding the admin scope."""
    if not principal.is_admin:
        raise AccountRefusalError(403, 'admin_required')
    return principal


def require_session(principal: PrincipalDep) -> Principal:
    """Account and step-up routes take a cookie session: a key is refused (403 ``scope_missing``)."""
    if not principal.is_session:
        raise AccountRefusalError(403, 'scope_missing')
    return principal


def require_reauth(principal: PrincipalDep) -> Principal:
    """403 ``reauth_required`` unless the session confirmed the person's password or passkey recently."""
    if not principal.reauth_fresh:
        raise AccountRefusalError(403, 'reauth_required')
    return principal


def require_scope(scope: str) -> Callable[[Principal], Principal]:
    """A dependency that refuses (403 ``scope_missing``) a principal without ``scope``."""

    def check(principal: PrincipalDep) -> Principal:
        if scope not in principal.scopes:
            raise AccountRefusalError(403, 'scope_missing')
        return principal

    return check
