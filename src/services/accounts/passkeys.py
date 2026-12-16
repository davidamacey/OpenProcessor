"""Passkeys: adding one, signing in with one, confirming with one, and managing them (chapter 13, lane L-PK).

Every ceremony call is py_webauthn 3.0.1 as its README documents it
(https://github.com/duo-labs/py_webauthn, "Registration" and "Authentication"): ``generate_*_options``,
``options_to_json_dict``, ``parse_*_credential_json`` and ``verify_*_response``. Nothing here reads
CBOR, COSE or base64url by hand.

What this module decides, in the library's terms:

* **The relying party** is the host of the request's ``Origin``, after that origin passed the allowed
  origins of ``AccountSettings`` (INTERFACE section 13): never the ``Host`` header, never a fixed setting. A
  passkey made on ``https://photos.example.test`` does not exist on ``http://localhost`` (another relying
  party), so each request is judged by its own origin. An IP address cannot be a relying party, and a
  page that is not HTTPS is a secure context only on ``localhost`` (W3C WebAuthn 3, "Relying Party
  Identifier"; passkeys.dev).
* **The challenge** is the library's 64 random bytes. ``auth_flows`` holds it for 5 minutes and spends
  it once, in one ``UPDATE ... RETURNING`` that commits before the response is verified, so a response
  that fails still uses the ceremony up and two concurrent verifications cannot both win.
* **The person** is named to the authenticator by their public id in bytes (the user handle), never by
  email; user verification and a resident key are required; no attestation is asked for.
* **The counter**: the library refuses a count that does not rise when either count is non-zero; a
  passkey that always answers 0 (a synced one) is accepted. A regression is audited as
  ``sign_in_failed`` with ``reason = 'counter'`` and shows in the person's activity.
"""

from __future__ import annotations

import base64
import datetime as dt
import ipaddress
import json
import uuid
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any, Final
from urllib.parse import urlsplit

import anyio.to_thread
from sqlalchemy.exc import IntegrityError
from webauthn import (
    generate_authentication_options,
    generate_registration_options,
    verify_authentication_response,
    verify_registration_response,
)
from webauthn.helpers import (
    options_to_json_dict,
    parse_authentication_credential_json,
    parse_registration_credential_json,
)
from webauthn.helpers.exceptions import WebAuthnException
from webauthn.helpers.structs import (
    AuthenticatorSelectionCriteria,
    AuthenticatorTransport,
    CredentialDeviceType,
    PublicKeyCredentialDescriptor,
    ResidentKeyRequirement,
    UserVerificationRequirement,
)

from src.config.accounts import account_settings
from src.db.repos import accounts
from src.domain.access import FLOW_TTL, MAX_PAGE
from src.domain.account_words import PASSKEY_WORDS
from src.domain.wire_ids import parse_dashed
from src.services.accounts import AccountRefusalError, audit, rate_limits, sessions, setup_links
from src.services.accounts.credentials import credential_tx
from src.services.accounts.sign_in import SignedIn


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession
    from webauthn.authentication.verify_authentication_response import VerifiedAuthentication

    from src.domain.account_records import (
        FlowRecord,
        PasskeyRecord,
        SessionRecord,
        SignInWays,
        UserRecord,
    )
    from src.schemas.curation.admin_settings import SignInSettings
    from src.services.accounts.sessions import IssuedSession

RELYING_PARTY_NAME: Final = 'OpenProcessor'
TIMEOUT_MS: Final = int(FLOW_TTL.total_seconds() * 1000)
"""The browser is told to give the person as long as the ceremony lives."""
LOCAL_NAME: Final = 'localhost'

KIND_REGISTER: Final = 'passkey_register'
KIND_SIGN_IN: Final = 'passkey_sign_in'
KIND_REAUTH: Final = 'passkey_reauth'
COUNTER_REFUSAL: Final = 'Response sign count of'
"""How py_webauthn 3.0.1 words its refusal of a count that did not rise (its
``verify_authentication_response``); a test calls the real library with a regressed count, so an upgrade
that rewords it fails there, not silently in the audit log."""


@dataclass(frozen=True, slots=True)
class RelyingParty:
    """The relying party id and the origin a ceremony is bound to."""

    rp_id: str
    origin: str


@dataclass(frozen=True, slots=True)
class Ceremony:
    """Options for the browser and the flow that spends the challenge."""

    flow_id: uuid.UUID
    options: dict[str, Any]


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip('[]'))
    except ValueError:
        return False
    return True


def _relying_party(origin: str | None) -> RelyingParty | None:
    """The relying party of an allowed origin that WebAuthn can use, else ``None``."""
    if origin is None or origin not in account_settings().allowed_origins():
        return None
    parts = urlsplit(origin)
    host = parts.hostname or ''
    if not host or _is_ip(host):
        return None
    if host == LOCAL_NAME or parts.scheme == 'https':
        return RelyingParty(host, origin)
    return None


def passkeys_offered(origin: str | None) -> bool:
    """Whether this page can use passkeys: its origin is allowed, has a domain name for a host, and is
    ``https`` or ``localhost`` (the secure contexts a relying party may be)."""
    return _relying_party(origin) is not None


def relying_party(origin: str | None) -> RelyingParty:
    """The relying party of a ceremony request, or 403 ``passkey_unavailable``."""
    party = _relying_party(origin)
    if party is None:
        raise AccountRefusalError(403, 'passkey_unavailable')
    return party


def _failed(status: int = 400) -> AccountRefusalError:
    return AccountRefusalError(status, 'passkey_failed')


def _descriptors(rows: list[tuple[bytes, list[str]]]) -> list[PublicKeyCredentialDescriptor]:
    found = []
    for credential_id, transports in rows:
        known = [AuthenticatorTransport(t) for t in transports if t in set(AuthenticatorTransport)]
        found.append(PublicKeyCredentialDescriptor(id=credential_id, transports=known or None))
    return found


def _flow_id(raw: str) -> uuid.UUID:
    parsed = parse_dashed(raw)
    if parsed is None:
        raise _failed()
    return parsed


async def _consume(flow_id: str, kind: str, now: dt.datetime, *, status: int = 400) -> FlowRecord:
    """Spend a ceremony in a transaction of its own that commits whatever the verification says."""
    wanted = _flow_id(flow_id)
    async with credential_tx('passkey ceremony') as session:
        flow = await accounts.consume_flow(session, wanted, kind, now)
    if flow is None:
        raise _failed(status)
    return flow


# --- registration ----------------------------------------------------------------------------


async def _registration_ceremony(
    session: AsyncSession,
    user: UserRecord,
    party: RelyingParty,
    *,
    session_key: int | None,
    now: dt.datetime,
) -> Ceremony:
    existing = await accounts.passkey_descriptors(session, user.user_key, limit=MAX_PAGE)
    options = generate_registration_options(
        rp_id=party.rp_id,
        rp_name=RELYING_PARTY_NAME,
        user_id=user.id.bytes,
        user_name=user.email or user.display_name or PASSKEY_WORDS['account_fallback'],
        user_display_name=user.display_name or None,
        timeout=TIMEOUT_MS,
        authenticator_selection=AuthenticatorSelectionCriteria(
            resident_key=ResidentKeyRequirement.REQUIRED,
            user_verification=UserVerificationRequirement.REQUIRED,
        ),
        exclude_credentials=_descriptors(existing),
    )
    flow_id = await accounts.insert_flow(
        session,
        kind=KIND_REGISTER,
        challenge=options.challenge,
        user_key=user.user_key,
        session_key=session_key,
        now=now,
        expires_at=now + FLOW_TTL,
    )
    return Ceremony(flow_id, options_to_json_dict(options))


async def registration_options(
    user_key: int, session_key: int, origin: str | None, context: audit.AuditContext
) -> Ceremony:
    """The options for adding a passkey to the signed-in person's account."""
    party = relying_party(origin)
    await rate_limits.count(
        'flow_create_address', rate_limits.address_key(context.ip), context=context
    )
    async with credential_tx('passkey registration options') as session:
        user = await accounts.user_by_key(session, user_key)
        if user is None or user.state != 'active':
            raise AccountRefusalError(403, 'user_not_active')
        return await _registration_ceremony(
            session, user, party, session_key=session_key, now=sessions.utc_now()
        )


@dataclass(frozen=True, slots=True)
class _Verified:
    credential_id: bytes
    public_key: bytes
    sign_count: int
    transports: list[str]
    aaguid: uuid.UUID
    backup_eligible: bool
    backed_up: bool


async def _verify_registration(
    credential: dict[str, Any], flow: FlowRecord, party: RelyingParty
) -> _Verified:
    try:
        parsed = parse_registration_credential_json(credential)
        verified = await anyio.to_thread.run_sync(
            partial(
                verify_registration_response,
                credential=parsed,
                expected_challenge=flow.challenge,
                expected_rp_id=party.rp_id,
                expected_origin=party.origin,
                require_user_verification=True,
            )
        )
        aaguid = parse_dashed(verified.aaguid)
    except WebAuthnException:
        raise _failed() from None
    if aaguid is None:
        raise _failed()
    return _Verified(
        credential_id=verified.credential_id,
        public_key=verified.credential_public_key,
        sign_count=verified.sign_count,
        transports=[t.value for t in parsed.response.transports or []],
        aaguid=aaguid,
        backup_eligible=verified.credential_device_type is CredentialDeviceType.MULTI_DEVICE,
        backed_up=verified.credential_backed_up,
    )


async def _store(
    session: AsyncSession, user_key: int, found: _Verified, now: dt.datetime
) -> PasskeyRecord:
    try:
        return await accounts.insert_passkey(
            session,
            user_key=user_key,
            credential_id=found.credential_id,
            public_key=found.public_key,
            sign_count=found.sign_count,
            transports=found.transports,
            aaguid=found.aaguid,
            backup_eligible=found.backup_eligible,
            backed_up=found.backed_up,
            name=PASSKEY_WORDS['default_name'].format(date=f'{now:%-d %B %Y}'),
            now=now,
        )
    except IntegrityError:
        raise _failed() from None


async def _audit_added(
    session: AsyncSession, context: audit.AuditContext, user_key: int, row: PasskeyRecord
) -> None:
    await audit.record_in(
        session,
        'passkey_added',
        'ok',
        context,
        subject_user_key=user_key,
        detail={'passkey_id': str(row.id), 'backed_up': row.backed_up},
    )


async def register(
    user_key: int,
    session_key: int,
    flow_id: str,
    credential: dict[str, Any],
    origin: str | None,
    context: audit.AuditContext,
) -> PasskeyRecord:
    """Verify the browser's answer and store the passkey, for the person who asked for the options."""
    party = relying_party(origin)
    await rate_limits.count(
        'passkey_verify_address', rate_limits.address_key(context.ip), context=context
    )
    now = sessions.utc_now()
    flow = await _consume(flow_id, KIND_REGISTER, now)
    if flow.user_key != user_key or flow.session_key != session_key:
        raise _failed()
    found = await _verify_registration(credential, flow, party)
    async with credential_tx('passkey add') as session:
        row = await _store(session, user_key, found, now)
        await _audit_added(session, context, user_key, row)
    return row


# --- a new account from a setup link ---------------------------------------------------------


async def setup_options(token: str, origin: str | None, context: audit.AuditContext) -> Ceremony:
    """The options for the first passkey of the person a setup link is for."""
    party = relying_party(origin)
    await rate_limits.count(
        'flow_create_address', rate_limits.address_key(context.ip), context=context
    )
    link = await setup_links.read(token, context)
    async with credential_tx('passkey setup options') as session:
        return await _registration_ceremony(
            session, link.user, party, session_key=None, now=sessions.utc_now()
        )


async def setup_register(
    token: str,
    flow_id: str,
    credential: dict[str, Any],
    origin: str | None,
    context: audit.AuditContext,
    *,
    display_name: str | None = None,
    email: str | None = None,
) -> setup_links.SetupResult:
    """Redeem a setup link with a passkey: the passkey is stored, the person is activated and signed in.

    The link is spent in the same transaction as the passkey, so a refused response does not use the
    link up. Redeeming it for a person who already has a way in is a reset: their sessions end."""
    party = relying_party(origin)
    await rate_limits.count(
        'passkey_verify_address', rate_limits.address_key(context.ip), context=context
    )
    link = await setup_links.read(token, context)
    user = link.user
    setup_links.require_email(user, email)
    now = sessions.utc_now()
    flow = await _consume(flow_id, KIND_REGISTER, now)
    if flow.user_key != user.user_key or flow.session_key is not None:
        raise _failed()
    found = await _verify_registration(credential, flow, party)
    try:
        async with credential_tx('passkey setup') as session:
            if (
                await accounts.redeem_setup_flow(session, setup_links.token_digest(token), now)
                != user.user_key
            ):
                raise AccountRefusalError(404, 'setup_link_invalid')
            done = await setup_links.finish(
                session,
                user,
                context,
                now,
                method='passkey',
                display_name=display_name,
                email=email,
            )
            row = await _store(session, user.user_key, found, now)
            acted = audit.AuditContext(
                ip=context.ip,
                user_agent=context.user_agent,
                actor_user_key=user.user_key,
                session_id=done.issued.session_id,
            )
            await _audit_added(session, acted, user.user_key, row)
    except IntegrityError:
        raise AccountRefusalError(409, 'email_taken') from None
    return replace(done, passkeys=done.passkeys + 1)


# --- an assertion: sign in and step-up -------------------------------------------------------


class _AssertionRefusedError(Exception):
    """An assertion that must not count; ``reason`` is the code the audit row carries."""

    def __init__(
        self, reason: str, *, passkey_id: uuid.UUID | None = None, subject: int | None = None
    ) -> None:
        super().__init__(reason)
        self.reason = reason
        self.passkey_id = passkey_id
        self.subject = subject

    def detail(self) -> dict[str, str]:
        found = {} if self.passkey_id is None else {'passkey_id': str(self.passkey_id)}
        return {'method': 'passkey', 'reason': self.reason, **found}


async def _verify_assertion(
    credential: dict[str, Any],
    flow: FlowRecord,
    party: RelyingParty,
    *,
    owner: int | None,
) -> tuple[PasskeyRecord, UserRecord, VerifiedAuthentication]:
    """Find the credential by its id (A8) and verify the answer against the ceremony.

    ``owner`` is the person the credential must belong to (a step-up); ``None`` takes whoever owns it
    (a sign-in, which also needs the user handle in the answer to be that person's public id). The
    library checks the challenge, origin, relying party, user verification, signature and count."""
    try:
        parsed = parse_authentication_credential_json(credential)
    except (WebAuthnException, ValueError):
        raise _AssertionRefusedError('malformed') from None
    async with credential_tx('passkey assertion lookup') as session:
        stored = await accounts.passkey_by_credential_id(session, parsed.raw_id)
        user = None if stored is None else await accounts.user_by_key(session, stored.user_key)
    if stored is None or user is None or (owner is not None and user.user_key != owner):
        raise _AssertionRefusedError('unknown_credential')
    if user.state != 'active':
        raise _AssertionRefusedError('user_not_active', subject=user.user_key)
    handle = parsed.response.user_handle
    if handle != user.id.bytes and (owner is None or handle is not None):
        raise _AssertionRefusedError('user_handle', subject=user.user_key)
    try:
        verified = await anyio.to_thread.run_sync(
            partial(
                verify_authentication_response,
                credential=parsed,
                expected_challenge=flow.challenge,
                expected_rp_id=party.rp_id,
                expected_origin=party.origin,
                credential_public_key=stored.public_key,
                credential_current_sign_count=stored.sign_count,
                require_user_verification=True,
            )
        )
    except (WebAuthnException, ValueError) as exc:
        reason = 'counter' if COUNTER_REFUSAL in str(exc) else 'verification'
        raise _AssertionRefusedError(reason, passkey_id=stored.id, subject=user.user_key) from None
    return stored, user, verified


async def _record_use(
    session: AsyncSession,
    stored: PasskeyRecord,
    verified: VerifiedAuthentication,
    now: dt.datetime,
) -> None:
    """Keep the new count; of two assertions that read the same count only one is recorded."""
    if not await accounts.use_passkey(
        session,
        stored.passkey_key,
        expected_count=stored.sign_count,
        new_count=verified.new_sign_count,
        backed_up=verified.credential_backed_up,
        now=now,
    ):
        raise _AssertionRefusedError('counter', passkey_id=stored.id, subject=stored.user_key)


def _acted(context: audit.AuditContext, user_key: int, session_id: uuid.UUID) -> audit.AuditContext:
    return audit.AuditContext(
        ip=context.ip, user_agent=context.user_agent, actor_user_key=user_key, session_id=session_id
    )


async def sign_in_options(origin: str | None, context: audit.AuditContext) -> Ceremony:
    """Options for a discoverable credential: no allow list, so the browser offers the person's own
    passkeys for this relying party and the answer names the person (the user handle)."""
    party = relying_party(origin)
    await rate_limits.count(
        'flow_create_address', rate_limits.address_key(context.ip), context=context
    )
    options = generate_authentication_options(
        rp_id=party.rp_id,
        timeout=TIMEOUT_MS,
        user_verification=UserVerificationRequirement.REQUIRED,
    )
    now = sessions.utc_now()
    async with credential_tx('passkey sign-in options') as session:
        flow_id = await accounts.insert_flow(
            session,
            kind=KIND_SIGN_IN,
            challenge=options.challenge,
            user_key=None,
            session_key=None,
            now=now,
            expires_at=now + FLOW_TTL,
        )
    return Ceremony(flow_id, options_to_json_dict(options))


async def sign_in(
    flow_id: str,
    credential: dict[str, Any],
    origin: str | None,
    context: audit.AuditContext,
    replaces: SessionRecord | None = None,
) -> SignedIn:
    """Verify a discoverable-credential assertion and sign the person in with a new session.

    Every refusal is one answer (401 ``passkey_failed``); its reason is in the ``sign_in_failed``
    audit row, and a count that went back shows in the person's activity. The session the request
    presented (``replaces``) ends with the sign-in."""
    party = relying_party(origin)
    await rate_limits.count(
        'passkey_verify_address', rate_limits.address_key(context.ip), context=context
    )
    now = sessions.utc_now()
    try:
        try:
            flow = await _consume(flow_id, KIND_SIGN_IN, now, status=401)
        except AccountRefusalError:
            raise _AssertionRefusedError('ceremony') from None
        stored, user, verified = await _verify_assertion(credential, flow, party, owner=None)
        async with credential_tx('passkey sign-in') as session:
            await _record_use(session, stored, verified, now)
            await accounts.mark_signed_in(session, user.user_key, now)
            issued = await sessions.issue(
                session,
                user_key=user.user_key,
                auth_method='passkey',
                now=now,
                ip=context.ip,
                user_agent=context.user_agent,
                replaces=replaces,
            )
            await audit.record_in(
                session,
                'sign_in',
                'ok',
                _acted(context, user.user_key, issued.session_id),
                subject_user_key=user.user_key,
                detail={'method': 'passkey', 'passkey_id': str(stored.id)},
            )
            count = await accounts.count_passkeys(session, user.user_key)
    except _AssertionRefusedError as refused:
        await audit.record(
            'sign_in_failed',
            'refused',
            context,
            subject_user_key=refused.subject,
            detail=refused.detail(),
        )
        raise _failed(401) from None
    return SignedIn(user, count, issued)


async def reauth_options(
    old: SessionRecord, origin: str | None, context: audit.AuditContext
) -> Ceremony:
    """Options for confirming the signed-in person with one of their own passkeys."""
    party = relying_party(origin)
    await rate_limits.count(
        'flow_create_address', rate_limits.address_key(context.ip), context=context
    )
    await rate_limits.ensure_room('step_up_person', str(old.user_key), context=context)
    now = sessions.utc_now()
    async with credential_tx('passkey step-up options') as session:
        own = await accounts.passkey_descriptors(session, old.user_key, limit=MAX_PAGE)
        if not own:
            raise _failed()
        options = generate_authentication_options(
            rp_id=party.rp_id,
            timeout=TIMEOUT_MS,
            allow_credentials=_descriptors(own),
            user_verification=UserVerificationRequirement.REQUIRED,
        )
        flow_id = await accounts.insert_flow(
            session,
            kind=KIND_REAUTH,
            challenge=options.challenge,
            user_key=old.user_key,
            session_key=old.session_key,
            now=now,
            expires_at=now + FLOW_TTL,
        )
    return Ceremony(flow_id, options_to_json_dict(options))


async def reauth(
    old: SessionRecord,
    flow_id: str,
    credential: dict[str, Any],
    origin: str | None,
    context: audit.AuditContext,
) -> IssuedSession:
    """Confirm the signed-in person with one of their passkeys: a new token and a fresh step-up
    window, as a password confirmation gives."""
    party = relying_party(origin)
    await rate_limits.count(
        'passkey_verify_address', rate_limits.address_key(context.ip), context=context
    )
    key = str(old.user_key)
    await rate_limits.ensure_room('step_up_person', key, context=context)
    now = sessions.utc_now()
    try:
        try:
            flow = await _consume(flow_id, KIND_REAUTH, now, status=401)
        except AccountRefusalError:
            raise _AssertionRefusedError('ceremony') from None
        if flow.user_key != old.user_key or flow.session_key != old.session_key:
            raise _AssertionRefusedError('ceremony')
        stored, _user, verified = await _verify_assertion(
            credential, flow, party, owner=old.user_key
        )
        async with credential_tx('passkey step-up') as session:
            await _record_use(session, stored, verified, now)
            issued = await sessions.rotate(
                session,
                old,
                now=now,
                ip=context.ip,
                user_agent=context.user_agent,
                confirmed=True,
            )
            await audit.record_in(
                session,
                'reauth',
                'ok',
                _acted(context, old.user_key, issued.session_id),
                subject_user_key=old.user_key,
                detail={'method': 'passkey', 'passkey_id': str(stored.id)},
            )
    except _AssertionRefusedError as refused:
        await rate_limits.record_failure('step_up_person', key)
        await audit.record(
            'reauth',
            'refused',
            _acted(context, old.user_key, old.id),
            subject_user_key=old.user_key,
            detail=refused.detail(),
        )
        raise _failed(401) from None
    await rate_limits.clear('step_up_person', key)
    return issued


# --- the person's own list ---------------------------------------------------------------------


class PasskeyNotFoundError(LookupError):
    """The person has no passkey with that id (another person's is the same answer)."""


def _encode_cursor(row: PasskeyRecord) -> str:
    raw = json.dumps([row.created_at.isoformat(), row.passkey_key]).encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip('=')


def _decode_cursor(cursor: str) -> tuple[dt.datetime, int]:
    try:
        stamp, key = json.loads(base64.urlsafe_b64decode(cursor + '=' * (-len(cursor) % 4)))
        return dt.datetime.fromisoformat(stamp), int(key)
    except (ValueError, TypeError):
        msg = 'the cursor is not one this route returned'
        raise ValueError(msg) from None


async def list_page(
    user_key: int, *, limit: int, cursor: str | None
) -> tuple[list[PasskeyRecord], str | None]:
    """A person's passkeys, oldest first; a bad cursor raises ``ValueError``."""
    after = None if cursor is None else _decode_cursor(cursor)
    size = min(max(limit, 1), MAX_PAGE)
    async with credential_tx('passkey list') as session:
        rows = await accounts.passkey_page(session, user_key, limit=size + 1, after=after)
    page = rows[:size]
    return page, _encode_cursor(page[-1]) if len(rows) > size else None


async def rename(user_key: int, passkey_id: uuid.UUID, name: str) -> PasskeyRecord:
    async with credential_tx('passkey rename') as session:
        row = await accounts.rename_passkey(session, user_key, passkey_id, name)
    if row is None:
        raise PasskeyNotFoundError
    return row


def _leaves_a_way_in(ways: SignInWays, sign_in: SignInSettings) -> bool:
    return (
        ways.other_passkeys > 0
        or (ways.password and sign_in.password_sign_in)
        or (ways.oidc and sign_in.oidc_enabled)
    )


async def remove(
    user_key: int, passkey_id: uuid.UUID, context: audit.AuditContext, sign_in: SignInSettings
) -> None:
    """Delete one of the person's passkeys unless it is their only way to sign in (409
    ``last_sign_in_method``). The person's row is locked while the others are counted."""
    async with credential_tx('passkey remove') as session:
        if await accounts.passkey_of_user(session, user_key, passkey_id) is None:
            raise PasskeyNotFoundError
        ways = await accounts.sign_in_ways(session, user_key, excluding=passkey_id)
        if ways is None or not _leaves_a_way_in(ways, sign_in):
            raise AccountRefusalError(409, 'last_sign_in_method')
        await accounts.delete_passkey(session, user_key, passkey_id)
        await audit.record_in(
            session,
            'passkey_removed',
            'ok',
            context,
            subject_user_key=user_key,
            detail={'passkey_id': str(passkey_id)},
        )
