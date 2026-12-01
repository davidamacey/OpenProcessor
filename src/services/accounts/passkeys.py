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

import ipaddress
import uuid
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any, Final
from urllib.parse import urlsplit

import anyio.to_thread
from sqlalchemy.exc import IntegrityError
from webauthn import generate_registration_options, verify_registration_response
from webauthn.helpers import options_to_json_dict, parse_registration_credential_json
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
from src.services.accounts import AccountRefusalError, audit, rate_limits, sessions, setup_links
from src.services.accounts.credentials import credential_tx


if TYPE_CHECKING:
    import datetime as dt

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.account_records import FlowRecord, PasskeyRecord, UserRecord

RELYING_PARTY_NAME: Final = 'OpenProcessor'
TIMEOUT_MS: Final = int(FLOW_TTL.total_seconds() * 1000)
"""The browser is told to give the person as long as the ceremony lives."""
LOCAL_NAME: Final = 'localhost'

KIND_REGISTER: Final = 'passkey_register'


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
    try:
        return uuid.UUID(raw)
    except ValueError:
        raise _failed() from None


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
        aaguid = uuid.UUID(verified.aaguid)
    except (WebAuthnException, ValueError):
        raise _failed() from None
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
    now = sessions.utc_now()
    flow = await _consume(flow_id, KIND_REGISTER, now)
    if flow.user_key != user.user_key or flow.session_key is not None:
        raise _failed()
    found = await _verify_registration(credential, flow, party)
    async with credential_tx('passkey setup') as session:
        if (
            await accounts.redeem_setup_flow(session, setup_links.token_digest(token), now)
            != user.user_key
        ):
            raise AccountRefusalError(404, 'setup_link_invalid')
        done = await setup_links.finish(session, user, context, now, method='passkey')
        row = await _store(session, user.user_key, found, now)
        acted = audit.AuditContext(
            ip=context.ip,
            user_agent=context.user_agent,
            actor_user_key=user.user_key,
            session_id=done.issued.session_id,
        )
        await _audit_added(session, acted, user.user_key, row)
    return replace(done, passkeys=done.passkeys + 1)
