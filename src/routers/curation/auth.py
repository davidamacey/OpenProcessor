"""``/curation/auth/...``: who is signing in, with what, and how a person leaves or confirms themselves.

Public routes (no credential): ``GET /auth/status``, ``POST /auth/login``, ``GET /auth/setup/{token}`` and
``POST /auth/setup/{token}/password``. Session routes: ``POST /auth/logout`` and ``POST /auth/reauth``;
``GET /auth/session`` answers any signed-in person; ``GET /auth/admin_check`` answers 204 for an
administrator (nginx's ``auth_request`` target). Every route is a thin adapter over
``src.services.accounts``: the class of each route is in ``src/routers/_access.py`` and ``authenticate``
has already enforced it. The routes that take a secret refuse a request that did not arrive over HTTPS
when the server is published beyond this host (finding F11).
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING, Annotated, overload
from urllib.parse import urlsplit

from fastapi import Depends, Request, Response
from fastapi.responses import RedirectResponse

from src.config.accounts import BIND_ADDRESS_VAR, is_loopback_address
from src.config.env import env_str
from src.core.auth import (
    PrincipalDep,
    clear_session_cookie,
    request_context,
    require_admin,
    set_session_cookie,
)
from src.core.client_ip import request_is_https, request_scheme
from src.core.sign_in_settings import SignInLoaded, SignInLoadedOrNone
from src.domain.access import PASSWORD_MAX_LENGTH, SIGN_IN_METHODS, STEP_UP_WINDOW
from src.domain.account_words import (
    ACCOUNT_HELP,
    ACCOUNT_REFUSALS,
    AUTH_METHOD_LABELS,
    LOGIN_ERROR_CODES,
    ROLE_LABELS,
    SESSION_KIND_LABELS,
    SIGN_IN_BUTTON_LABELS,
)
from src.routers.curation.projects import global_router
from src.schemas.curation.accounts import (
    AuthMethodOffer,
    AuthStatus,
    LoginRequest,
    LogoutAnswer,
    PasskeyOptions,
    PasskeyVerifyRequest,
    ReauthRequest,
    SessionInfo,
    SetupInfo,
    SetupPasskeyVerifyRequest,
    SetupPasswordRequest,
    UserSelf,
)
from src.schemas.curation.admin_settings import SignInSettings
from src.services.accounts import (
    AccountRefusalError,
    credentials,
    oidc,
    passkeys,
    setup_links,
    sign_in,
)
from src.services.accounts.sessions import IssuedSession, utc_now


if TYPE_CHECKING:
    from src.domain.account_records import SessionRecord, UserRecord


LOOPBACK_NAMES = frozenset({'localhost', '127.0.0.1', '::1'})


def require_secure_transport(request: Request) -> None:
    """403 ``https_required`` when the server is published beyond this host and the request did not
    arrive over HTTPS. It guards a person who typed ``http://<lan address>``; it is not an identity check."""
    if not is_loopback_address(env_str(BIND_ADDRESS_VAR)) and not request_is_https(request):
        raise AccountRefusalError(403, 'https_required')


SecureTransport = Annotated[None, Depends(require_secure_transport)]


@overload
def iso(moment: dt.datetime) -> str: ...
@overload
def iso(moment: None) -> None: ...
def iso(moment: dt.datetime | None) -> str | None:
    if moment is None:
        return None
    return moment.astimezone(dt.UTC).strftime('%Y-%m-%dT%H:%M:%SZ')


def _host_is_loopback(request: Request) -> bool:
    host = request.headers.get('host', '')
    name = urlsplit(f'//{host}').hostname or ''
    return name in LOOPBACK_NAMES


def _page_origin(request: Request) -> str | None:
    """The origin of the page asking: the ``Origin`` header when the browser sent one, else the scheme
    and ``Host`` of a plain read (a GET carries no ``Origin``). Only an offer is judged by it; a
    ceremony is judged by its own ``Origin`` header."""
    origin = request.headers.get('origin')
    if origin:
        return origin
    host = request.headers.get('host')
    return f'{request_scheme(request)}://{host}' if host else None


_FAILURE_MESSAGES = {
    'passkey': ACCOUNT_REFUSALS['passkey_failed'],
    'oidc': ACCOUNT_REFUSALS['oidc_failed'],
}


def _offers(request: Request, settings: SignInSettings) -> list[AuthMethodOffer]:
    """The ways to sign in and whether this server offers each one now, with the reason when it does not."""
    passkeys_ok = passkeys.passkeys_offered(_page_origin(request))
    state = {
        'password': (settings.password_sign_in, None),
        'passkey': (passkeys_ok, None if passkeys_ok else 'passkey_unavailable'),
        'oidc': (settings.oidc_enabled, None if settings.oidc_enabled else 'oidc_not_configured'),
    }
    offers = []
    for method in SIGN_IN_METHODS:
        offered, code = state[method]
        offers.append(
            AuthMethodOffer(
                method=method,
                label=SIGN_IN_BUTTON_LABELS[method],
                offered=offered,
                reason_code=code,
                reason=None if code is None else ACCOUNT_REFUSALS[code],
                button_text=settings.oidc_button_text if method == 'oidc' and offered else None,
                failure_message=_FAILURE_MESSAGES.get(method),
            )
        )
    return offers


async def _reauth_offers(
    request: Request, settings: SignInSettings, user: UserRecord, n_passkeys: int
) -> list[AuthMethodOffer]:
    """The ways this person can confirm who they are: of the ways of the server, those they have. The
    password is one whenever they have a password (``POST /auth/reauth`` takes it even where people do
    not sign in with one)."""
    linked = settings.oidc_enabled and await oidc.can_reauth(user.user_key, settings.oidc_issuer)
    has = {'password': user.password_hash is not None, 'passkey': n_passkeys > 0, 'oidc': linked}
    return [
        o.model_copy(
            update={
                'label': AUTH_METHOD_LABELS[o.method],
                'offered': o.offered or o.method == 'password',
            }
        )
        for o in _offers(request, settings)
        if has[o.method]
    ]


def user_self(user: UserRecord, passkeys: int) -> UserSelf:
    return UserSelf(
        user_id=str(user.id),
        email=user.email,
        display_name=user.display_name,
        role=user.role,
        role_label=ROLE_LABELS[user.role],
        is_owner=user.is_owner,
        has_password=user.password_hash is not None,
        has_pin=user.pin_hash is not None,
        passkey_count=passkeys,
        require_passkey=user.require_passkey,
    )


def _until(start: dt.datetime | None, window: dt.timedelta, now: dt.datetime) -> str | None:
    if start is None or start + window <= now:
        return None
    return iso(start + window)


def _info_from_issued(
    user: UserRecord, passkeys: int, issued: IssuedSession, method: str
) -> SessionInfo:
    from src.core.auth import person_scopes

    now = utc_now()
    return SessionInfo(
        user=user_self(user, passkeys),
        session_id=str(issued.session_id),
        auth_method=method,
        auth_method_label=AUTH_METHOD_LABELS[method],
        scopes=sorted(person_scopes(user.role)),
        expires_at=iso(issued.expires_at) or '',
        idle_expires_at=iso(issued.idle_expires_at) or '',
        reauth_until=_until(issued.reauth_at, STEP_UP_WINDOW, now),
        elevated_until=iso(issued.elevated_until) if issued.elevated_until else None,
    )


def _info_from_record(user: UserRecord, passkeys: int, record: SessionRecord) -> SessionInfo:
    from src.core.auth import person_scopes

    now = utc_now()
    return SessionInfo(
        user=user_self(user, passkeys),
        session_id=str(record.id),
        auth_method=record.auth_method,
        auth_method_label=AUTH_METHOD_LABELS[record.auth_method],
        scopes=sorted(person_scopes(user.role)),
        expires_at=iso(record.expires_at) or '',
        idle_expires_at=iso(record.idle_expires_at) or '',
        reauth_until=_until(record.reauth_at, STEP_UP_WINDOW, now),
        elevated_until=iso(record.elevated_until)
        if record.elevated_until and record.elevated_until > now
        else None,
    )


@global_router.get('/auth/status', response_model=AuthStatus, tags=['auth'])
async def auth_status(request: Request, loaded: SignInLoaded) -> AuthStatus:
    """What the sign-in page needs before anyone is known."""
    pending = await credentials.owner_is_pending()
    return AuthStatus(
        setup_required=pending,
        setup_message=ACCOUNT_REFUSALS['setup_required'] if pending else None,
        methods=_offers(request, loaded.sign_in),
        account_help=ACCOUNT_HELP,
        password_min_length=loaded.sign_in.password_min_length,
        password_max_length=PASSWORD_MAX_LENGTH,
        secure_context=request_is_https(request) or _host_is_loopback(request),
    )


@global_router.post('/auth/login', response_model=SessionInfo, tags=['auth'])
async def login(
    body: LoginRequest,
    request: Request,
    response: Response,
    _secure: SecureTransport,
    loaded: SignInLoaded,
) -> SessionInfo:
    """Sign in with an email and password: a new session in the cookie; the session the request
    presented, if any, ends."""
    signed = await sign_in.sign_in_with_password(
        body.email,
        body.password,
        request_context(request),
        loaded.sign_in,
        request.state.session_record,
    )
    set_session_cookie(response, signed.issued.token, signed.issued.expires_at, utc_now())
    return _info_from_issued(signed.user, signed.passkeys, signed.issued, 'password')


@global_router.post('/auth/logout', response_model=LogoutAnswer, tags=['auth'])
async def logout(request: Request, response: Response, loaded: SignInLoadedOrNone) -> LogoutAnswer:
    """End the session in the cookie and clear the cookie."""
    record: SessionRecord = request.state.session_record
    await sign_in.sign_out(record, request_context(request))
    clear_session_cookie(response)
    return LogoutAnswer(
        end_session_url=await oidc.end_session_url(record, _request_origin(request), loaded)
    )


def _info_from_key(user: UserRecord, passkeys: int, scopes: frozenset[str]) -> SessionInfo:
    """What a key is told about itself: the person it acts for, its own scopes and no session."""
    return SessionInfo(
        kind='key',
        kind_label=SESSION_KIND_LABELS['key'],
        user=user_self(user, passkeys),
        session_id=None,
        auth_method=None,
        auth_method_label=None,
        scopes=sorted(scopes),
        expires_at=None,
        idle_expires_at=None,
        reauth_until=None,
        elevated_until=None,
    )


@global_router.get('/auth/session', response_model=SessionInfo, tags=['auth'])
async def session_info(
    request: Request, principal: PrincipalDep, loaded: SignInLoadedOrNone
) -> SessionInfo:
    """The signed-in person and this session; for a key, the person it acts for and its scopes."""
    record: SessionRecord | None = request.state.session_record
    if principal.user_key is None:  # a service key acts for no person
        raise AccountRefusalError(403, 'scope_missing')
    user, passkeys = await credentials.load_self(principal.user_key)
    if record is None:
        return _info_from_key(user, passkeys, principal.scopes)
    # Unreadable settings leave no provider; a password and a passkey do not depend on them.
    settings = SignInSettings() if loaded is None else loaded.sign_in
    return _info_from_record(user, passkeys, record).model_copy(
        update={'reauth_methods': await _reauth_offers(request, settings, user, passkeys)}
    )


@global_router.post('/auth/reauth', status_code=204, tags=['auth'])
async def reauth(body: ReauthRequest, request: Request, _secure: SecureTransport) -> Response:
    """Confirm the password: a new token and a fresh ten-minute step-up window."""
    record: SessionRecord = request.state.session_record
    issued = await sign_in.reauth_with_password(record, body.password, request_context(request))
    answer = Response(status_code=204)
    set_session_cookie(answer, issued.token, issued.expires_at, utc_now())
    return answer


@global_router.get('/auth/admin_check', status_code=204, tags=['auth'])
async def admin_check(_admin: Annotated[object, Depends(require_admin)]) -> Response:
    """204 for an administrator: the target of nginx's ``auth_request`` for the gateway sub-paths."""
    return Response(status_code=204)


@global_router.get('/auth/setup/{token}', response_model=SetupInfo, tags=['auth'])
async def setup_info(
    token: str, request: Request, _secure: SecureTransport, loaded: SignInLoaded
) -> SetupInfo:
    """What a person sees before choosing a way to sign in."""
    link = await setup_links.read(token, request_context(request))
    return SetupInfo(
        display_name=link.user.display_name,
        email=link.user.email,
        email_editable=link.user.email is None,
        methods=_offers(request, loaded.sign_in),
        expires_at=iso(link.expires_at) or '',
        password_min_length=loaded.sign_in.password_min_length,
        password_max_length=PASSWORD_MAX_LENGTH,
        require_passkey=link.user.require_passkey,
    )


@global_router.post('/auth/setup/{token}/password', response_model=SessionInfo, tags=['auth'])
async def setup_password(
    token: str,
    body: SetupPasswordRequest,
    request: Request,
    response: Response,
    _secure: SecureTransport,
    loaded: SignInLoaded,
) -> SessionInfo:
    """Redeem a setup link by choosing a password: signed in with a new session."""
    done = await setup_links.complete_with_password(
        token,
        body.password,
        display_name=body.display_name,
        email=body.email,
        context=request_context(request),
        min_length=loaded.sign_in.password_min_length,
    )
    set_session_cookie(response, done.issued.token, done.issued.expires_at, utc_now())
    return _info_from_issued(done.user, done.passkeys, done.issued, 'setup')


@global_router.post(
    '/auth/setup/{token}/passkey/options', response_model=PasskeyOptions, tags=['auth']
)
async def setup_passkey_options(
    token: str, request: Request, _secure: SecureTransport
) -> PasskeyOptions:
    """The browser's options for the first passkey of the person a setup link is for."""
    ceremony = await passkeys.setup_options(
        token, request.headers.get('origin'), request_context(request)
    )
    return PasskeyOptions(flow_id=str(ceremony.flow_id), options=ceremony.options)


@global_router.post('/auth/setup/{token}/passkey/verify', response_model=SessionInfo, tags=['auth'])
async def setup_passkey_verify(
    token: str,
    body: SetupPasskeyVerifyRequest,
    request: Request,
    response: Response,
    _secure: SecureTransport,
) -> SessionInfo:
    """Redeem a setup link with a passkey: signed in with a new session."""
    done = await passkeys.setup_register(
        token,
        body.flow_id,
        body.credential,
        request.headers.get('origin'),
        request_context(request),
        display_name=body.display_name,
        email=body.email,
    )
    set_session_cookie(response, done.issued.token, done.issued.expires_at, utc_now())
    return _info_from_issued(done.user, done.passkeys, done.issued, 'setup')


@global_router.post('/auth/passkey/sign_in/options', response_model=PasskeyOptions, tags=['auth'])
async def passkey_sign_in_options(request: Request) -> PasskeyOptions:
    """The browser's options for signing in with a discoverable passkey: no email is typed first."""
    ceremony = await passkeys.sign_in_options(
        request.headers.get('origin'), request_context(request)
    )
    return PasskeyOptions(flow_id=str(ceremony.flow_id), options=ceremony.options)


@global_router.post('/auth/passkey/sign_in/verify', response_model=SessionInfo, tags=['auth'])
async def passkey_sign_in_verify(
    body: PasskeyVerifyRequest, request: Request, response: Response
) -> SessionInfo:
    """Verify the passkey's answer: a new session in the cookie."""
    signed = await passkeys.sign_in(
        body.flow_id,
        body.credential,
        request.headers.get('origin'),
        request_context(request),
        request.state.session_record,
    )
    set_session_cookie(response, signed.issued.token, signed.issued.expires_at, utc_now())
    return _info_from_issued(signed.user, signed.passkeys, signed.issued, 'passkey')


@global_router.post('/auth/reauth/passkey/options', response_model=PasskeyOptions, tags=['auth'])
async def reauth_passkey_options(request: Request) -> PasskeyOptions:
    """The browser's options for confirming the signed-in person with one of their passkeys."""
    record: SessionRecord = request.state.session_record
    ceremony = await passkeys.reauth_options(
        record, request.headers.get('origin'), request_context(request)
    )
    return PasskeyOptions(flow_id=str(ceremony.flow_id), options=ceremony.options)


@global_router.post('/auth/reauth/passkey/verify', status_code=204, tags=['auth'])
async def reauth_passkey_verify(body: PasskeyVerifyRequest, request: Request) -> Response:
    """Confirm with the passkey: a new token and a fresh ten-minute step-up window."""
    record: SessionRecord = request.state.session_record
    issued = await passkeys.reauth(
        record,
        body.flow_id,
        body.credential,
        request.headers.get('origin'),
        request_context(request),
    )
    answer = Response(status_code=204)
    set_session_cookie(answer, issued.token, issued.expires_at, utc_now())
    return answer


# --- single sign-on (OpenID Connect) ---------------------------------------------------------------
# A provider round trip is a browser navigation, so a refusal the sign-in page words goes back to it as
# ``/login?error=<code>`` (303); any other refusal answers as every account route does.


def _request_origin(request: Request) -> str | None:
    host = request.headers.get('host')
    return None if not host else f'{request_scheme(request)}://{host}'.lower()


def _clear_flow_cookie(response: Response) -> None:
    response.delete_cookie(oidc.FLOW_COOKIE, path='/', secure=True, httponly=True, samesite='lax')


def _login_error(exc: AccountRefusalError) -> Response:
    if exc.code not in LOGIN_ERROR_CODES:
        raise exc
    response = RedirectResponse(f'{oidc.LOGIN_PATH}?error={exc.code}', status_code=303)
    _clear_flow_cookie(response)
    return response


def _to_provider(started: oidc.Started) -> Response:
    response = RedirectResponse(started.url, status_code=303)
    response.set_cookie(
        oidc.FLOW_COOKIE,
        started.browser_secret,
        max_age=oidc.FLOW_COOKIE_MAX_AGE,
        path='/',
        secure=True,
        httponly=True,
        samesite='lax',
    )
    return response


@global_router.get(
    '/auth/oidc/start', status_code=303, response_class=Response, tags=['auth'], response_model=None
)
async def oidc_start(
    request: Request, loaded: SignInLoaded, return_to: str | None = None
) -> Response:
    """Begin single sign-on: 303 to the provider, with the cookie that binds this browser to the flow."""
    try:
        return _to_provider(
            await oidc.start(
                request_context(request),
                loaded=loaded,
                return_to=return_to,
                request_origin=_request_origin(request),
            )
        )
    except AccountRefusalError as exc:
        return _login_error(exc)


@global_router.get(
    '/auth/oidc/callback',
    status_code=303,
    response_class=Response,
    tags=['auth'],
    response_model=None,
)
async def oidc_callback(
    request: Request,
    loaded: SignInLoaded,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
) -> Response:
    """The provider sends the browser back: signed in and 303 to where the person was going, or 303 to
    the sign-in page with the reason's code."""
    try:
        done = await oidc.callback(
            request_context(request),
            loaded=loaded,
            code=code,
            state=state,
            provider_error=error,
            browser_secret=request.cookies.get(oidc.FLOW_COOKIE),
            request_origin=_request_origin(request),
            replaces=request.state.session_record,
        )
    except AccountRefusalError as exc:
        return _login_error(exc)
    response = RedirectResponse(done.return_to, status_code=303)
    set_session_cookie(response, done.issued.token, done.issued.expires_at, utc_now())
    _clear_flow_cookie(response)
    return response


@global_router.get(
    '/auth/oidc/reauth',
    status_code=303,
    response_class=Response,
    tags=['auth'],
    response_model=None,
)
async def oidc_reauth(
    request: Request, loaded: SignInLoaded, return_to: str | None = None
) -> Response:
    """Confirm a signed-in person at the provider: 303 to it asking to sign them in again; the callback
    gives a new session with a fresh step-up window."""
    record: SessionRecord = request.state.session_record
    try:
        return _to_provider(
            await oidc.start_reauth(
                record,
                request_context(request),
                loaded=loaded,
                return_to=return_to,
                request_origin=_request_origin(request),
            )
        )
    except AccountRefusalError as exc:
        return _login_error(exc)
