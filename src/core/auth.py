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

A link visitor is the fourth kind of principal (chapter 15): on a ``link`` route the cookie of the path's
link (``__Host-op_link_<link_id>``) names a visitor session, and nothing else counts there (a person's session
cookie or key is ignored, never mixed); with no such cookie the request is the one 404 before any database
access. Anywhere else the link cookie is ignored. Who the visitor may read is the guard's
(``src.services.sharing.guard``), not this module's.
"""

from __future__ import annotations

import logging
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Final, Literal, cast

from fastapi import Depends, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from fastapi.routing import iter_route_contexts
from sqlalchemy.exc import SQLAlchemyError

from src.config.accounts import account_settings
from src.config.database import DatabaseConfigError
from src.core import csrf
from src.core.cache_headers import keep_share_refusal_out_of_caches
from src.core.client_ip import client_address, refresh_trusted_fronts
from src.db.session import bind_user_actor, system_actor
from src.domain.access import ADMIN_SCOPE, DATABASE_FREE_ROUTES, PERSON_KEY_SCOPES, SESSION_COOKIE
from src.domain.account_words import ACCOUNT_REFUSALS
from src.domain.share_words import link_cookie_name
from src.schemas.curation.config_common import error_body
from src.services.accounts import (
    AccountRefusalError,
    audit,
    credentials,
    locked_access,
    rate_limits,
    sessions,
)
from src.services.projects import membership
from src.services.projects.registry import get_project_registry
from src.services.sharing import link_sessions, refusals


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import AsyncIterator, Callable, Iterator

    from fastapi import FastAPI

    from src.db.repos.share_directory import LinkSessionRecord
    from src.domain.access import Role, RouteClass
    from src.domain.account_records import KeyRecord, SessionRecord

logger = logging.getLogger(__name__)

PrincipalKind = Literal['user', 'job', 'service', 'link']
_STATE_READ_ERRORS = (SQLAlchemyError, OSError, DatabaseConfigError)
"""What an unreadable owner state may be: only the wording of a 401 depends on it, so these degrade to
``not_signed_in``."""


@dataclass(frozen=True, slots=True)
class Principal:
    """Who a request acts as: a person (a cookie session or a key), a job's key, a service's key or a link
    visitor (``link_*`` fields: the link's wire id and key, the library it belongs to, the visitor session's
    key and state, the name the visitor gave; no person)."""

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
    link_id: uuid.UUID | None = None
    link_key: int | None = None
    link_project_id: uuid.UUID | None = None
    link_session_key: int | None = None
    link_state: str | None = None
    guest_name: str | None = None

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


def set_session_cookie(
    response: Response, token: str, expires_at: dt.datetime, now: dt.datetime
) -> None:
    """The session cookie: ``__Host-`` (``Secure``, ``Path=/``, no ``Domain``), ``HttpOnly``,
    ``SameSite=Lax``, living until the session's absolute expiry."""
    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=max(int((expires_at - now).total_seconds()), 0),
        path='/',
        secure=True,
        httponly=True,
        samesite='lax',
    )


def clear_session_cookie(response: Response) -> None:
    """Delete the session cookie with the attributes it was set with (a browser matches on them)."""
    response.delete_cookie(SESSION_COOKIE, path='/', secure=True, httponly=True, samesite='lax')


def set_link_cookie(
    response: Response, link_id: uuid.UUID, token: str, expires_at: dt.datetime, now: dt.datetime
) -> None:
    """A link visitor's cookie: ``__Host-op_link_<link_id>`` (``Secure``, ``Path=/``, no ``Domain``),
    ``HttpOnly``, ``SameSite=Strict`` (OWASP Session Management Cheat Sheet), living until the session's
    expiry. One cookie per link, so two links open in one browser keep their own sessions."""
    response.set_cookie(
        link_cookie_name(str(link_id)),
        token,
        max_age=max(int((expires_at - now).total_seconds()), 0),
        path='/',
        secure=True,
        httponly=True,
        samesite='strict',
    )


def clear_link_cookie(response: Response, link_id: uuid.UUID) -> None:
    """Delete a link's cookie with the attributes it was set with (a browser matches on them)."""
    response.delete_cookie(
        link_cookie_name(str(link_id)), path='/', secure=True, httponly=True, samesite='strict'
    )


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

    async def handler(request: Request, exc: Exception) -> JSONResponse:
        assert isinstance(exc, AccountRefusalError)
        return keep_share_refusal_out_of_caches(request, refusal_response(exc))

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


def request_context(request: Request) -> audit.AuditContext:
    """Where a request came from, for audit rows and the address and browser of a new session."""
    principal: Principal | None = getattr(request.state, 'principal', None)
    return audit.AuditContext(
        ip=client_address(request),
        user_agent=request.headers.get('user-agent', ''),
        actor_user_key=None if principal is None else principal.user_key,
        session_id=None if principal is None else principal.session_id,
        api_key_id=None if principal is None else principal.api_key_id,
    )


def person_scopes(role: str) -> frozenset[str]:
    """The scopes a cookie session holds: every one its role allows (a key holds its own)."""
    return frozenset(
        scope for scope in PERSON_KEY_SCOPES if scope != ADMIN_SCOPE or role == 'admin'
    )


def session_principal(record: SessionRecord, now: dt.datetime) -> Principal:
    return Principal(
        kind='user',
        scopes=person_scopes(record.role),
        user_key=record.user_key,
        user_id=record.user_id,
        role=cast('Role', record.role),
        is_owner=record.is_owner,
        session_key=record.session_key,
        session_id=record.id,
        auth_method=record.auth_method,
        reauth_fresh=sessions.reauth_fresh(record, now),
        elevated=sessions.elevated(record, now),
    )


def key_principal(record: KeyRecord) -> Principal:
    return Principal(
        kind=cast('PrincipalKind', record.kind if record.kind != 'person' else 'user'),
        scopes=frozenset(record.scopes),
        user_key=record.user_key,
        user_id=record.user_id,
        role=cast('Role | None', record.role),
        is_owner=bool(record.is_owner),
        api_key_key=record.key_key,
        api_key_id=record.id,
        service_name=record.service_name,
        project_id=record.project_id,
    )


def _bearer_secret(authorization: str) -> str | None:
    scheme, _, value = authorization.partition(' ')
    return credentials.parse_api_key(value.strip()) if scheme.lower() == 'bearer' else None


async def _resolve_key(request: Request, authorization: str, now: dt.datetime) -> Principal:
    """Statement A2: the key must exist, be unexpired and unrevoked, and its person active."""
    secret = _bearer_secret(authorization)
    record = None if secret is None else await credentials.lookup_key(secret)
    live = (
        record is not None
        and record.revoked_at is None
        and (record.expires_at is None or now < record.expires_at)
    )
    if record is None or not live:
        await rate_limits.count(
            'failed_key_address',
            rate_limits.address_key(client_address(request)),
            context=request_context(request),
        )
        raise AccountRefusalError(401, 'not_signed_in')
    if record.kind != 'service' and record.state != 'active':
        raise AccountRefusalError(403, 'user_not_active')
    await credentials.touch_key(record, now)
    return key_principal(record)


async def _resolve_cookie(token: str, now: dt.datetime) -> tuple[Principal, SessionRecord]:
    """Statement A1: the session must be live and its person active (401 ``session_expired``)."""
    record = await credentials.lookup_session(token)
    if record is None:
        raise AccountRefusalError(401, 'session_expired', clear_cookie=True)
    sessions.refuse_if_ended(record, now)
    await credentials.touch_session(record, now)
    return session_principal(record, now), record


def _check_csrf(request: Request, *, has_cookie: bool, public_auth_post: bool) -> None:
    allowed = account_settings().allowed_origins()
    if not csrf.request_allowed(
        request.method,
        request.headers,
        allowed,
        has_cookie=has_cookie,
        public_auth_post=public_auth_post,
    ):
        raise AccountRefusalError(403, 'csrf_origin_mismatch')


async def _unsigned() -> AccountRefusalError:
    """401 for a request with no credential: ``setup_required`` while the owner has not set up."""
    try:
        pending = await credentials.owner_is_pending()
    except _STATE_READ_ERRORS as exc:
        logger.warning('owner_state_unreadable error=%s', type(exc).__name__)
        pending = False
    return AccountRefusalError(401, 'setup_required' if pending else 'not_signed_in')


def link_principal(found: LinkSessionRecord) -> Principal:
    link = found.link
    return Principal(
        kind='link',
        scopes=frozenset(),
        link_id=link.link_id,
        link_key=link.link_key,
        link_project_id=link.project_id,
        link_session_key=found.session_key,
        link_state=found.state,
        guest_name=found.guest_name,
    )


async def _resolve_link(request: Request) -> tuple[Principal, LinkSessionRecord]:
    """The visitor of a ``link`` route: the cookie of the path's link, read before anything else. No cookie,
    or one that names no session of this link, is the one 404; the session is judged (revoked, at the gate,
    expired) by the guard."""
    try:
        link_id = uuid.UUID(str(request.path_params.get('link_id')))
    except ValueError:
        raise refusals.not_found('malformed_id') from None
    token = request.cookies.get(link_cookie_name(str(link_id)))
    if token is None:
        raise refusals.not_found('no_cookie')
    _check_csrf(request, has_cookie=True, public_auth_post=False)
    found = await link_sessions.read(token)
    if found is None or found.link.link_id != link_id:
        raise refusals.not_found('no_session')
    return link_principal(found), found


KEY_REFUSED_PREFIXES: Final = ('/curation/auth/', '/curation/account/')
KEY_ALLOWED_AUTH_ROUTE: Final = ('GET', '/curation/auth/session')


def _authorize(
    request: Request, principal: Principal, klass: RouteClass, method: str, template: str
) -> None:
    """The route's class against the principal: who may call it, and the scope a key needs."""
    keyed = principal.session_key is None
    refused = (
        template.startswith(KEY_REFUSED_PREFIXES) and (method, template) != KEY_ALLOWED_AUTH_ROUTE
    )
    if keyed and (refused or klass == 'session'):
        raise AccountRefusalError(403, 'scope_missing')
    if klass == 'admin' and principal.role != 'admin':
        raise AccountRefusalError(403, 'scope_missing' if keyed else 'admin_required')
    if klass == 'shared' and principal.project_id is not None:
        raise AccountRefusalError(
            403, 'scope_missing'
        )  # a key limited to one library reaches no share
    rules: AccessRules | None = getattr(request.app.state, 'access_rules', None)
    scope = ADMIN_SCOPE if rules is None else rules.required_scope(klass, method, template)
    if scope is not None and scope not in principal.scopes:
        raise AccountRefusalError(403, 'scope_missing')


async def _refusal_after_membership(
    request: Request, principal: Principal | None, refusal: AccountRefusalError
) -> AccountRefusalError | HTTPException:
    """The refusal a route's class or scope earned, unless the route names a project the caller may not
    reach: then the one 404 ``project_not_found`` every project route answers, so no scope refusal tells
    that the project exists. Runs once the database actor is bound (membership is read as that person)."""
    slug = request.path_params.get('project')
    if slug is None or principal is None:
        return refusal
    record = await get_project_registry().lookup(str(slug))
    if record is None or not await membership.may_reach(record, key_project=principal.project_id):
        return HTTPException(
            status_code=404,
            detail=error_body('project_not_found', f"no project named '{slug}'", project=str(slug)),
        )
    return refusal


@contextmanager
def _database_actor(principal: Principal | None) -> Iterator[None]:
    """The person (or, for a service key, the system) every transaction of this request acts as."""
    if principal is None:
        yield
    elif principal.kind == 'service':
        with system_actor(f'service key {principal.service_name}'):
            yield
    elif principal.user_key is not None:
        with bind_user_actor(principal.user_key):
            yield
    else:
        yield


async def authenticate(request: Request) -> AsyncIterator[None]:
    """Find who is calling, set ``request.state.principal`` and bind them as the database actor.

    The order is INTERFACE section 6: a cookie and an ``Authorization`` header together are 400
    ``two_credentials``; a key is checked (statement A2); else the cookie (statement A1) and then the
    cross-site rule; with no credential a public route proceeds and any other is 401. It is an async
    generator because the actor is a context variable: set in a sync dependency (run in a thread) it
    would never reach the endpoint (``bind_path_project`` has the same rule).
    """
    request.state.principal = None
    request.state.session_record = None
    request.state.link_session = None
    await refresh_trusted_fronts()
    klass, template = request_class(request)
    if (request.method, template) in DATABASE_FREE_ROUTES:
        yield
        return
    if klass == 'link':
        request.state.principal, request.state.link_session = await _resolve_link(request)
        yield
        return
    token = request.cookies.get(SESSION_COOKIE)
    authorization = request.headers.get('authorization')
    if token is not None and authorization is not None:
        raise AccountRefusalError(400, 'two_credentials')
    public_post = csrf.is_public_auth_post(klass, request.method, template)
    principal: Principal | None = None
    refusal: AccountRefusalError | None = None
    if token is None and authorization is None:
        _check_csrf(request, has_cookie=False, public_auth_post=public_post)
        if klass != 'public':
            raise await _unsigned()
    else:
        now = sessions.utc_now()
        try:
            if authorization is not None:
                principal = await _resolve_key(request, authorization, now)
            elif token is not None:
                principal, record = await _resolve_cookie(token, now)
                request.state.session_record = record
        except AccountRefusalError:
            if klass != 'public':
                raise
        _check_csrf(request, has_cookie=token is not None, public_auth_post=public_post)
        if principal is not None and klass != 'public':
            try:
                _authorize(request, principal, klass, request.method, template)
            except AccountRefusalError as refused:
                refusal = refused
    request.state.principal = principal
    with _database_actor(principal), locked_access.bound(request.state.session_record):
        if refusal is not None:
            raise await _refusal_after_membership(request, principal, refusal)
        yield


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
