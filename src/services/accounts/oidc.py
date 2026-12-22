"""Single sign-on: who a provider's sign-in is, and what the server does with it (chapter 13).

``oidc_provider`` speaks the protocol (the authorization URL, the code exchange, the ID token check); this
module stores the flow, binds it to the browser and decides the account rules.

**The flow.** ``start`` makes four random values: the ``state`` (the flow is found by its SHA-256 in
``auth_flows.token_sha256``), the ``nonce`` and the PKCE ``code_verifier`` (kept server side) and a
browser secret that goes to the browser in the cookie ``__Host-op_flow`` (its SHA-256 is
``auth_flows.browser_sha256``). The callback claims the flow with one ``UPDATE ... RETURNING`` that needs
the state, the cookie, an unused row and an unexpired one together, so a code and a state an attacker
planted in a victim's browser by a link do not match the victim's cookie and sign no one in (RFC 9700
section 4.7: the verifier or state must be bound to the user agent).

**The accounts.** A person is found by (issuer, subject). A first sign-in links only a person who was added
and never set up a way to sign in (state ``pending``, no password, no passkey, not the owner, not an
administrator) and only through a verified email; any other account with that email is refused, so a provider
claim never attaches to an account that already has credentials. Otherwise, with the auto-create setting, a
person is made (role ``user``, state ``active``) from a verified email that no account holds. The role claim
(a list of strings, the administrator group setting in it) and the quota claim (gibibytes)
are applied at every sign-in and never to the owner's role.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import secrets
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Final

from src.config.accounts import AccountSettings, account_settings
from src.config.env import EnvError
from src.db.models.accounts import RETURN_TO_NOT, RETURN_TO_PATTERN
from src.db.repos import accounts, oidc_flows
from src.domain.access import FLOW_TTL
from src.services.accounts import (
    AccountRefusalError,
    admin,
    audit,
    oidc_provider,
    rate_limits,
    sessions,
)
from src.services.accounts.credentials import credential_tx
from src.services.accounts.oidc_provider import ProviderConfig, ProviderError


if TYPE_CHECKING:
    import datetime as dt

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.account_records import SessionRecord, UserRecord
    from src.schemas.curation.admin_settings import SignInSettings
    from src.services.accounts.sessions import IssuedSession
    from src.services.server_settings.store import SignInRead

logger = logging.getLogger(__name__)

FLOW_COOKIE: Final = '__Host-op_flow'
"""``Secure; HttpOnly; SameSite=Lax; Path=/``, five minutes: the browser half of a provider round trip."""
FLOW_COOKIE_MAX_AGE: Final = int(FLOW_TTL.total_seconds())
CALLBACK_PATH: Final = '/curation/auth/oidc/callback'
LOGIN_PATH: Final = '/login'
DEFAULT_RETURN: Final = '/'
GIB: Final = 1024**3
MAX_QUOTA_BYTES: Final = 2**62
"""Below the largest ``bigint``; a larger claim is a mistake, not a quota."""
MAX_DISPLAY_NAME: Final = 120
MAX_PARAMETER: Final = 2048
"""A longer ``code`` or ``state`` is not a provider's."""
_RETURN_TO = re.compile(RETURN_TO_PATTERN)
_RETURN_TO_FORBIDDEN = re.compile(RETURN_TO_NOT)


@dataclass(frozen=True, slots=True)
class Started:
    """A flow just made: where to send the browser and the secret that goes in its cookie."""

    url: str
    browser_secret: str


@dataclass(frozen=True, slots=True)
class Finished:
    """A callback that ended in a session: the token goes to the cookie, the person to ``return_to``."""

    issued: IssuedSession
    return_to: str


def safe_return_to(value: str | None) -> str:
    """``value`` when it is a relative path of the whitelist the table's check also holds (no host, no
    ``//``, no backslash), else ``/``."""
    if value and _RETURN_TO.fullmatch(value) and not _RETURN_TO_FORBIDDEN.match(value):
        return value
    return DEFAULT_RETURN


def _digest(value: str) -> bytes:
    return hashlib.sha256(value.encode()).digest()


def _config(sign_in: SignInSettings, settings: AccountSettings, revision: int) -> ProviderConfig:
    """The provider to talk to, from the server setting read at ``revision`` (the provider cache keys on it, so a
    changed setting never reaches an old discovery document or key set)."""
    issuer, client_id = sign_in.oidc_issuer, sign_in.oidc_client_id
    if not sign_in.oidc_enabled or issuer is None or client_id is None:
        raise AccountRefusalError(404, 'oidc_not_configured')
    try:
        secret = settings.oidc_client_secret()
    except EnvError as exc:
        logger.error('oidc_client_secret_unreadable variable=%s', exc.name)
        raise AccountRefusalError(503, 'oidc_not_configured') from None
    return ProviderConfig(
        issuer=issuer,
        client_id=client_id,
        client_secret=secret,
        scopes=sign_in.oidc_scopes,
        allow_http=sign_in.oidc_allow_http,
        settings_revision=revision,
    )


def origin_of_request(settings: AccountSettings, request_origin: str | None) -> str:
    """The origin the provider sends the browser back to: the one this request came to when it is an
    allowed origin, else the public one. Nothing else (a forged ``Host`` header cannot name a new one)."""
    if request_origin is not None and request_origin in settings.allowed_origins():
        return request_origin
    if settings.public_origin is None:
        raise AccountRefusalError(404, 'oidc_not_configured')
    return settings.public_origin


async def _refuse(
    context: audit.AuditContext,
    reason: str,
    *,
    kind: str = 'sign_in_failed',
    actor: int | None = None,
) -> None:
    await audit.record(
        kind,
        'refused',
        replace(context, actor_user_key=actor),
        subject_user_key=actor,
        detail={'method': 'oidc', 'reason': reason},
    )


async def _begin(
    kind: str,
    context: audit.AuditContext,
    *,
    loaded: SignInRead,
    return_to: str | None,
    request_origin: str | None,
    user_key: int | None = None,
    session_key: int | None = None,
) -> Started:
    settings = account_settings()
    config = _config(loaded.sign_in, settings, loaded.revision)
    redirect_uri = origin_of_request(settings, request_origin) + CALLBACK_PATH
    await rate_limits.count(
        'flow_create_address', rate_limits.address_key(context.ip), context=context
    )
    state, browser, nonce = (secrets.token_urlsafe(32) for _ in range(3))
    verifier = secrets.token_urlsafe(64)
    try:
        url = await oidc_provider.authorization_url(
            config,
            redirect_uri=redirect_uri,
            state=state,
            nonce=nonce,
            code_verifier=verifier,
            confirm=kind == 'oidc_reauth',
        )
    except ProviderError as exc:
        await _refuse(context, f'provider: {exc.reason}', actor=user_key)
        raise AccountRefusalError(502, 'oidc_failed') from None
    now = sessions.utc_now()
    async with credential_tx('oidc flow') as session:
        await oidc_flows.insert_flow(
            session,
            kind=kind,
            token_sha256=_digest(state),
            browser_sha256=_digest(browser),
            nonce=nonce,
            code_verifier=verifier,
            return_to=safe_return_to(return_to),
            user_key=user_key,
            session_key=session_key,
            now=now,
            expires_at=now + FLOW_TTL,
        )
    return Started(url, browser)


async def start(
    context: audit.AuditContext,
    *,
    loaded: SignInRead,
    return_to: str | None,
    request_origin: str | None,
) -> Started:
    """Begin a sign-in: a flow row, and the provider's address for the browser."""
    return await _begin(
        'oidc_sign_in', context, loaded=loaded, return_to=return_to, request_origin=request_origin
    )


async def can_reauth(user_key: int, issuer: str | None) -> bool:
    """Whether the person has an account at the provider the server uses now."""
    async with credential_tx('oidc reauth lookup') as session:
        linked = await oidc_flows.linked_subject(session, user_key)
    return linked is not None and linked[0] == issuer


async def start_reauth(
    record: SessionRecord,
    context: audit.AuditContext,
    *,
    loaded: SignInRead,
    return_to: str | None,
    request_origin: str | None,
) -> Started:
    """Begin a confirmation of a signed-in person: the provider is asked to sign them in again."""
    config = _config(loaded.sign_in, account_settings(), loaded.revision)
    if not await can_reauth(record.user_key, config.issuer):
        raise AccountRefusalError(403, 'oidc_account_not_linked')
    return await _begin(
        'oidc_reauth',
        context,
        loaded=loaded,
        return_to=return_to,
        request_origin=request_origin,
        user_key=record.user_key,
        session_key=record.session_key,
    )


async def callback(
    context: audit.AuditContext,
    *,
    loaded: SignInRead,
    code: str | None,
    state: str | None,
    provider_error: str | None,
    browser_secret: str | None,
    request_origin: str | None,
    replaces: SessionRecord | None = None,
) -> Finished:
    """The provider sent the browser back. Every refusal is 4xx ``oidc_failed`` (or a code the sign-in
    page words): the reason is audited, never shown. A sign-in ends the session the request presented
    (``replaces``)."""
    settings = account_settings()
    sign_in = loaded.sign_in
    config = _config(sign_in, settings, loaded.revision)
    redirect_uri = origin_of_request(settings, request_origin) + CALLBACK_PATH
    await rate_limits.count(
        'flow_create_address', rate_limits.address_key(context.ip), context=context
    )
    if (
        provider_error
        or not code
        or not state
        or not browser_secret
        or max(len(code), len(state), len(browser_secret)) > MAX_PARAMETER
    ):
        await _refuse(context, 'provider error' if provider_error else 'callback arguments')
        raise AccountRefusalError(400, 'oidc_failed')
    now = sessions.utc_now()
    async with credential_tx('oidc callback flow') as session:
        flow = await oidc_flows.claim_flow(
            session,
            token_sha256=_digest(state),
            browser_sha256=_digest(browser_secret),
            now=now,
        )
    if flow is None or flow.nonce is None or flow.code_verifier is None:
        await _refuse(context, 'flow not found, used, expired or another browser')
        raise AccountRefusalError(400, 'oidc_failed')
    kind = 'reauth' if flow.kind == 'oidc_reauth' else 'sign_in_failed'
    try:
        claims = await oidc_provider.exchange(
            config,
            redirect_uri=redirect_uri,
            code=code,
            code_verifier=flow.code_verifier,
            nonce=flow.nonce,
            now=int(now.timestamp()),
        )
    except ProviderError as exc:
        await _refuse(context, f'provider: {exc.reason}', kind=kind, actor=flow.user_key)
        raise AccountRefusalError(401, 'oidc_failed') from None
    try:
        if flow.kind == 'oidc_reauth':
            issued = await _confirm(config, flow, claims, context, now)
        else:
            issued = await _sign_in(config, sign_in, claims, context, now, replaces)
    except AccountRefusalError as refusal:
        await _refuse(context, refusal.code, kind=kind, actor=flow.user_key)
        raise
    return Finished(issued, safe_return_to(flow.return_to))


# --- the account rules ------------------------------------------------------------------------


def _verified_email(claims: dict[str, Any]) -> str | None:
    """The email claim, only when the provider says it is verified (the JSON boolean ``true``)."""
    email = claims.get('email')
    if claims.get('email_verified') is True and isinstance(email, str) and email.strip():
        return email.strip()
    return None


def _display_name(claims: dict[str, Any], email: str) -> str:
    for key in ('name', 'preferred_username'):
        value = claims.get(key)
        if isinstance(value, str) and value.strip():
            return ' '.join(value.split())[:MAX_DISPLAY_NAME]
    return email.split('@', 1)[0][:MAX_DISPLAY_NAME]


async def _linkable(session: AsyncSession, existing: UserRecord) -> bool:
    """An account a provider may attach to: waiting for its first way to sign in, an ordinary member."""
    return (
        existing.state == 'pending'
        and not existing.is_owner
        and existing.role == 'user'
        and existing.password_hash is None
        and not await accounts.has_sign_in_method(session, existing.user_key)
    )


async def _first_sign_in(
    session: AsyncSession,
    config: ProviderConfig,
    settings: SignInSettings,
    claims: dict[str, Any],
    context: audit.AuditContext,
    now: dt.datetime,
) -> tuple[UserRecord, bool, bool]:
    """The person a provider account that nobody is linked to becomes: ``(person, created, linked)``."""
    subject = str(claims['sub'])
    email = _verified_email(claims)
    if email is None:
        raise AccountRefusalError(403, 'oidc_account_not_linked')
    existing = await accounts.user_by_email(session, email)
    if existing is not None:
        linked = await _linkable(session, existing) and await oidc_flows.link_pending(
            session, existing.user_key, config.issuer, subject, now
        )
        found = await accounts.user_by_key(session, existing.user_key) if linked else None
        if found is None:
            raise AccountRefusalError(403, 'oidc_account_not_linked')
        await accounts.supersede_setup_flows(session, found.user_key, now)
        return found, False, True
    if not settings.oidc_auto_create:
        raise AccountRefusalError(403, 'oidc_account_not_linked')
    try:
        made = await admin.create_person(
            session,
            email=email,
            display_name=_display_name(claims, email),
            role='user',
            state='active',
            created_by_user_key=None,
            oidc_issuer=config.issuer,
            oidc_subject=subject,
            context=context,
            now=now,
        )
    except AccountRefusalError:
        raise AccountRefusalError(403, 'oidc_account_not_linked') from None
    return made, True, False


def _claimed_role(settings: SignInSettings, claims: dict[str, Any]) -> str | None:
    """``admin`` when the role claim lists the administrator group, ``user`` when it lists anything else
    or nothing, ``None`` when no claim is configured. A token without the claim is an empty list: a
    provider (Dex) omits ``groups`` for a person in none, and that person must lose the role (fail
    closed). A claim that is present but neither a string nor a list is malformed and changes nothing."""
    name = settings.oidc_role_claim
    if name is None:
        return None
    value = claims.get(name, [])
    groups = [value] if isinstance(value, str) else value
    if not isinstance(groups, list):
        return None
    return 'admin' if settings.oidc_admin_group in groups else 'user'


def _claimed_quota(settings: SignInSettings, claims: dict[str, Any]) -> int | None:
    """The quota claim (gibibytes) in bytes; ``None`` when none is configured, present and sensible."""
    name = settings.oidc_quota_claim
    value = None if name is None else claims.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or value < 0 or value * GIB > MAX_QUOTA_BYTES:
        return None
    return round(value * GIB)


async def _apply_claims(
    session: AsyncSession,
    settings: SignInSettings,
    user: UserRecord,
    claims: dict[str, Any],
    context: audit.AuditContext,
    now: dt.datetime,
) -> None:
    """The provider's role and quota, through the admin functions (never a second writer of ``users``)."""
    changed: list[str] = []
    role = _claimed_role(settings, claims)
    if role is not None and not user.is_owner and role != user.role:
        await admin.set_role(session, user.user_key, role, context=context, now=now)
        changed.append('role')
    quota = _claimed_quota(settings, claims)
    if quota is not None and quota != await oidc_flows.quota_of(session, user.user_key):
        await admin.set_quota(session, user.user_key, quota, context=context, now=now)
        changed.append('quota_bytes')
    if changed:
        await audit.record_in(
            session,
            'oidc_claims_applied',
            'ok',
            context,
            subject_user_key=user.user_key,
            detail={'fields': changed},
        )


async def _sign_in(
    config: ProviderConfig,
    settings: SignInSettings,
    claims: dict[str, Any],
    context: audit.AuditContext,
    now: dt.datetime,
    replaces: SessionRecord | None,
) -> IssuedSession:
    async with credential_tx('oidc sign-in') as session:
        user = await accounts.user_by_oidc(session, config.issuer, str(claims['sub']))
        created = linked = False
        if user is None:
            user, created, linked = await _first_sign_in(
                session, config, settings, claims, context, now
            )
        if user.state != 'active':
            raise AccountRefusalError(403, 'user_not_active')
        await _apply_claims(session, settings, user, claims, context, now)
        await accounts.mark_signed_in(session, user.user_key, now)
        issued = await sessions.issue(
            session,
            user_key=user.user_key,
            auth_method='oidc',
            now=now,
            ip=context.ip,
            user_agent=context.user_agent,
            replaces=replaces,
        )
        await oidc_flows.set_session_issuer(session, issued.session_key, config.issuer)
        await audit.record_in(
            session,
            'sign_in',
            'ok',
            replace(context, actor_user_key=user.user_key, session_id=issued.session_id),
            subject_user_key=user.user_key,
            detail={'method': 'oidc', 'created': created, 'linked': linked},
        )
    return issued


async def _confirm(
    config: ProviderConfig,
    flow: oidc_flows.OidcFlow,
    claims: dict[str, Any],
    context: audit.AuditContext,
    now: dt.datetime,
) -> IssuedSession:
    """A step-up: the same person signed in again at the provider (``auth_time`` after the flow began)."""
    auth_time = claims.get('auth_time')
    started = flow.created_at.timestamp() - oidc_provider.LEEWAY
    fresh = (
        not isinstance(auth_time, bool)
        and isinstance(auth_time, (int, float))
        and started <= auth_time <= now.timestamp() + oidc_provider.LEEWAY
    )
    if not fresh or flow.session_key is None:
        raise AccountRefusalError(401, 'oidc_failed')
    async with credential_tx('oidc reauth') as session:
        person = await accounts.user_by_oidc(session, config.issuer, str(claims['sub']))
        old = await accounts.session_by_key(session, flow.session_key)
        if person is None or old is None or person.user_key != old.user_key:
            raise AccountRefusalError(401, 'oidc_failed')
        sessions.refuse_if_ended(old, now)
        issued = await sessions.rotate(
            session, old, now=now, ip=context.ip, user_agent=context.user_agent, confirmed=True
        )
        await oidc_flows.set_session_issuer(session, issued.session_key, config.issuer)
        await audit.record_in(
            session,
            'reauth',
            'ok',
            replace(context, actor_user_key=old.user_key, session_id=issued.session_id),
            subject_user_key=old.user_key,
            detail={'method': 'oidc'},
        )
    return issued


async def end_session_url(
    record: SessionRecord, request_origin: str | None, loaded: SignInRead | None
) -> str | None:
    """Where to send the browser to end the person's session at the provider too (RP-Initiated Logout 1.0),
    for a session the provider made. ``None`` when the session is not one, the provider offers no such
    address, or it cannot be reached (or the server settings cannot be read): the local sign-out has already
    happened and must not depend on it."""
    if record.auth_method != 'oidc' or loaded is None:
        return None
    settings = account_settings()
    try:
        config = _config(loaded.sign_in, settings, loaded.revision)
        origin = origin_of_request(settings, request_origin)
        return await oidc_provider.end_session_url(
            config, post_logout_redirect_uri=origin + LOGIN_PATH
        )
    except (AccountRefusalError, ProviderError):
        logger.warning('oidc_end_session_unavailable')
        return None
