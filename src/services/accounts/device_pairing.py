"""Connect a phone by approving it on the signed-in computer (plan ``docs/design/phone_approve_connect_plan.md``).

The shape of the OAuth 2.0 Device Authorization Grant (RFC 8628, https://www.rfc-editor.org/rfc/rfc8628), turned
round so the screen that is already signed in makes the code and the phone, which has the camera, reads it:

1. The computer (cookie session, step-up) calls :func:`start`: a pairing row with the SHA-256 of a 256-bit code,
   the person, their library and a five-minute life. The Phones page draws the code in the QR code.
2. The phone calls :func:`preview` (the account and library it would join, shown before it asks) and then
   :func:`claim` with its name and its PKCE challenge (RFC 7636, S256): the first claim wins, once.
3. The computer polls :func:`status` and, seeing the named phone, calls :func:`decide` (step-up again).
4. The phone polls :func:`poll` with the code and its verifier. RFC 8628 section 3.5: ``authorization_pending``
   until a verdict, ``slow_down`` when it asks within :data:`POLL_INTERVAL`, ``access_denied``, ``expired_token``;
   on approval the row is spent and the key made exactly as the browser path makes it
   (:func:`device_connect.make_device_key`).

Because the code is made by the approver's own session, the remote-phishing case of RFC 8628 section 5.4 (a device's
code typed by a deceived person) does not arise; a photographed QR code yields nothing without the computer's
approval of the named phone, and the PKCE verifier binds the key to the claimant. Every other failure is the one 401
``device_code_invalid``. The code, the verifier and the key's secret are never logged or audited.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Final, Literal

from src.db.repos import phone_connect, phone_pairing
from src.db.session import async_session_factory, deployment_tx, system_actor
from src.domain import phone_words
from src.services.accounts import api_keys, audit, rate_limits
from src.services.accounts.credentials import person_tx
from src.services.accounts.device_connect import (
    CODE_TTL,
    LibraryNotOwnedError,
    challenge_matches,
    code_digest,
    invalid_code,
    make_device_key,
    new_code,
)
from src.services.accounts.sessions import utc_now
from src.services.library.scope import refuse_reserved_library
from src.services.rejections import rejection


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.core.exceptions import RequestRejectedError
    from src.schemas.curation.config_common import ErrorCode

POLL_INTERVAL: Final = dt.timedelta(seconds=5)
"""RFC 8628 section 3.2 ``interval`` default: the phone waits this long between polls."""
COMPUTER_POLL_SECONDS: Final = 2
"""How long the computer's page waits between reads of the pairing."""

PairingState = Literal['open', 'waiting', 'approved', 'denied', 'connected', 'expired']


@dataclasses.dataclass(frozen=True, slots=True)
class Started:
    pairing_id: uuid.UUID
    code: str
    expires_at: dt.datetime


@dataclasses.dataclass(frozen=True, slots=True)
class PairingView:
    state: PairingState
    device_name: str | None
    platform: str | None
    expires_at: dt.datetime


def _refusal(code: ErrorCode, status: int = 400) -> RequestRejectedError:
    return rejection(status, code, phone_words.REFUSAL_WORDS[code])


@asynccontextmanager
async def _phone_tx(reason: str) -> AsyncIterator[AsyncSession]:
    """The phone has no session and the row is found before the person is known: the system, deployment-wide."""
    async with async_session_factory()() as session:
        with system_actor(reason):
            async with deployment_tx(session, reason):
                yield session


async def start(user_key: int, project_slug: str, context: audit.AuditContext) -> Started:
    """A new pairing for the person's own library. Raises :class:`LibraryNotOwnedError`, or 429 over the limit."""
    await rate_limits.count(
        'flow_create_address',
        'device_pairing',
        rate_limits.address_key(context.ip),
        context=context,
    )
    await refuse_reserved_library(project_slug)
    code = new_code()
    pairing = uuid.uuid4()
    expires_at = utc_now() + CODE_TTL
    async with person_tx(user_key, 'device pairing: start') as session:
        project = await phone_connect.owned_library(session, user_key, project_slug)
        if project is None:
            raise LibraryNotOwnedError
        await phone_pairing.insert_pairing(
            session,
            digest=code_digest(code),
            user_key=user_key,
            project=project,
            pairing=pairing,
            expires_at=expires_at,
        )
    return Started(pairing, code, expires_at)


def state_of(found: phone_pairing.Status, now: dt.datetime) -> PairingState:
    """What the computer shows: a spent row is ``connected`` whatever its clock says."""
    if found.used_at is not None:
        return 'connected'
    if found.denied_at is not None:
        return 'denied'
    if found.expires_at <= now:
        return 'expired'
    if found.approved_at is not None:
        return 'approved'
    return 'waiting' if found.claimed_at is not None else 'open'


async def status(user_key: int, pairing: uuid.UUID) -> PairingView:
    async with person_tx(user_key, 'device pairing: status') as session:
        found = await phone_pairing.status(session, pairing, user_key)
    if found is None:
        raise _refusal('pairing_not_found', 404)
    return PairingView(
        state_of(found, utc_now()), found.device_name, found.platform, found.expires_at
    )


async def decide(
    user_key: int, pairing: uuid.UUID, *, approve: bool, context: audit.AuditContext
) -> PairingView:
    """Approve or turn away the phone that claimed the pairing, with its audit row in the same transaction."""
    kind = 'device_pairing_approved' if approve else 'device_pairing_denied'
    async with person_tx(user_key, f'device pairing: {kind}') as session:
        verdict = await phone_pairing.decide(
            session, pairing, user_key, approve=approve, now=utc_now()
        )
        if verdict is not None:
            await audit.record_in(
                session,
                kind,
                'ok',
                context,
                subject_user_key=user_key,
                project_id=verdict.project_id,
                detail={'device': verdict.device_name, 'pairing_id': str(pairing)},
            )
        found = await phone_pairing.status(session, pairing, user_key)
    if found is None:
        raise _refusal('pairing_not_found', 404)
    if verdict is None:
        raise _refusal('pairing_not_waiting', 409)
    return PairingView(
        state_of(found, utc_now()), found.device_name, found.platform, found.expires_at
    )


async def _phone_limit(context: audit.AuditContext) -> None:
    await rate_limits.count(
        'device_token_address',
        'device_pairing',
        rate_limits.address_key(context.ip),
        context=context,
    )


async def preview(code: str, context: audit.AuditContext) -> phone_pairing.Preview:
    """The account and library an open pairing joins, for the phone to show before it claims."""
    await _phone_limit(context)
    async with _phone_tx('device pairing: preview') as session:
        found = await phone_pairing.preview(session, code_digest(code), utc_now())
    if found is None:
        raise invalid_code()
    return found


async def claim(
    code: str, *, device_name: str, platform: str, challenge: str, context: audit.AuditContext
) -> None:
    """The phone's one claim of an open pairing; a second claim, or any other failure, is the one 401."""
    await _phone_limit(context)
    async with _phone_tx('device pairing: claim') as session:
        claimed = await phone_pairing.claim(
            session,
            code_digest(code),
            device_name=device_name,
            platform=platform,
            challenge=challenge,
            now=utc_now(),
        )
    if not claimed:
        raise invalid_code()


PollOutcome = Literal[
    'approved', 'authorization_pending', 'slow_down', 'access_denied', 'expired_token'
]


def poll_outcome(found: phone_pairing.Claimed, now: dt.datetime) -> PollOutcome:
    """RFC 8628 section 3.5, in this order: a verdict or the clock ends the wait; a poll too soon is slowed."""
    if found.denied_at is not None:
        return 'access_denied'
    if found.expires_at <= now:
        return 'expired_token'
    if found.approved_at is not None:
        return 'approved'
    if found.polled_at is not None and now - found.polled_at < POLL_INTERVAL:
        return 'slow_down'
    return 'authorization_pending'


async def poll(code: str, verifier: str, context: audit.AuditContext) -> api_keys.CreatedKey:
    """The phone's poll: the key once approved (the row spent in the same transaction), else the RFC 8628 answer."""
    await rate_limits.count(
        'device_token_address', 'device_token', rate_limits.address_key(context.ip), context=context
    )
    digest = code_digest(code)
    flow = digest.hex()
    await rate_limits.ensure_room('device_code_wrong', 'device_flow', flow, context=context)
    now = utc_now()
    async with _phone_tx('device pairing: poll') as session:
        found = await phone_pairing.lock_claimed(session, digest)
        if found is None:
            raise invalid_code()
        if not challenge_matches(verifier, found.challenge):
            await rate_limits.record_failure('device_code_wrong', 'device_flow', flow)
            raise invalid_code()
        outcome = poll_outcome(found, now)
        if outcome == 'approved':
            await phone_connect.use_code(session, digest, now)
        elif outcome in ('authorization_pending', 'slow_down'):
            await phone_pairing.mark_polled(session, digest, now)
    if outcome != 'approved':
        raise _refusal(outcome)
    actor = dataclasses.replace(context, actor_user_key=found.user_key)
    return await make_device_key(found.user_key, found.device_name, actor)
