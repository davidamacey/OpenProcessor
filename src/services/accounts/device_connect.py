"""The device connect: a phone gets its own revocable API key through the system browser (chapter 16 L-DC).

The flow is OAuth 2.0 for native apps (RFC 8252, https://www.rfc-editor.org/rfc/rfc8252) with PKCE
(RFC 7636, https://www.rfc-editor.org/rfc/rfc7636, S256 only). It is not the device authorization grant of
RFC 8628: the phone has a browser, so no code is typed on a second screen. What RFC 8628 section 5 says of
brute force still holds and is applied here: a code with 256 bits of entropy, a five-minute life, one use,
and a rate limit per address and per code.

1. The app sends the person to the web page, which calls :func:`issue_code` after the sign-in and step-up:
   a row of ``phone_connect_codes`` holds the SHA-256 of a random code, the app's challenge, the person
   and the library they own; the answer is the ``io.github.davidamacey.cropwright://`` address the page
   opens (RFC 8252 section 7.1).
2. The app posts the code and its verifier to :func:`redeem_code`: the code is found by its hash, must be
   unused and unexpired, ``BASE64URL(SHA-256(verifier))`` must equal the challenge (constant time, RFC 7636
   section 4.6), and the row is spent in the same transaction. The key is then made by chapter 13's key
   service as the person, with the four scopes a backup needs. Every failure is one refusal, 401
   ``device_code_invalid``, whatever its cause.

The code, the verifier and the key's secret are never logged and never put in an audit row. The statements
are in ``src.db.repos.phone_connect``. The redemption runs as the system, in a deployment-wide transaction:
the phone has no session, and the code row is found before the person is known.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import hmac
import secrets
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Final
from urllib.parse import urlencode

from authlib.oauth2.rfc7636 import create_s256_code_challenge
from sqlalchemy.exc import DBAPIError

from src.db.repos import phone_connect as repo
from src.db.session import actor_refusal, async_session_factory, deployment_tx, system_actor
from src.domain import phone_words
from src.services.accounts import api_keys, audit, rate_limits
from src.services.accounts.credentials import person_tx
from src.services.library.scope import refuse_reserved_library
from src.services.rejections import rejection


if TYPE_CHECKING:
    import uuid
    from collections.abc import AsyncIterator

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.core.exceptions import RequestRejectedError

CODE_TTL: Final = dt.timedelta(minutes=5)
CODE_BYTES: Final = 32
"""Random bytes of a code; ``token_urlsafe`` makes them 43 base64url characters."""
REDIRECT_SCHEME: Final = 'io.github.davidamacey.cropwright'
"""The private-use scheme of the app: a reversed domain the project controls (RFC 8252 section 7.1)."""
DEVICE_KEY_SCOPES: Final[tuple[str, ...]] = (
    'library.read',
    'library.write',
    'upload',
    'curation.read',
)
"""What a phone's key may do: read and back up into the person's libraries. No admin, no key management."""


class LibraryNotOwnedError(Exception):
    """The library named in the request is unknown or not the person's own."""


def new_code() -> str:
    """A fresh one-time code (the CSPRNG of ``secrets``, https://docs.python.org/3/library/secrets.html)."""
    return secrets.token_urlsafe(CODE_BYTES)


def code_digest(code: str) -> bytes:
    """What ``phone_connect_codes.code_sha256`` holds. A code has 256 bits of entropy, so a fast hash is
    enough (the rule of ``src.domain.api_key_secrets``) and the row is found by it."""
    return hashlib.sha256(code.encode()).digest()


def challenge_matches(verifier: str, challenge: str) -> bool:
    """RFC 7636 section 4.6 for S256, in constant time. Authlib 1.9.10 makes the challenge of a verifier."""
    made = create_s256_code_challenge(verifier)
    return hmac.compare_digest(made.encode(), challenge.encode())


def redirect_url(code: str, state: str) -> str:
    """The address the web page opens to hand the code and the app's own ``state`` back to the app."""
    return f'{REDIRECT_SCHEME}://connect?{urlencode({"code": code, "state": state})}'


def key_name(device_name: str) -> str:
    return f'Cropwright on {device_name}'


def invalid_code() -> RequestRejectedError:
    """The one answer to every failure of the token route: 401 ``device_code_invalid``."""
    return rejection(401, 'device_code_invalid', phone_words.REFUSAL_WORDS['device_code_invalid'])


async def issue_code(
    user_key: int,
    *,
    project_slug: str,
    device_name: str,
    platform: str,
    challenge: str,
    state: str,
    context: audit.AuditContext,
) -> str:
    """Make a code for the person's own library and answer the redirect to open. Raises
    :class:`LibraryNotOwnedError` when the library is not theirs, and 429 when the address is over its limit."""
    await rate_limits.count(
        'flow_create_address',
        'device_connect',
        rate_limits.address_key(context.ip),
        context=context,
    )
    await refuse_reserved_library(project_slug)
    code = new_code()
    async with person_tx(user_key, 'device connect code') as session:
        project = await repo.owned_library(session, user_key, project_slug)
        if project is None:
            raise LibraryNotOwnedError
        await repo.insert_code(
            session,
            digest=code_digest(code),
            user_key=user_key,
            project=project,
            device_name=device_name,
            platform=platform,
            challenge=challenge,
            state=state,
            expires_at=dt.datetime.now(dt.UTC) + CODE_TTL,
        )
    return redirect_url(code, state)


@asynccontextmanager
async def _redeem_tx() -> AsyncIterator[AsyncSession]:
    reason = 'device connect: redeem a code'
    async with async_session_factory()() as session:
        with system_actor(reason):
            async with deployment_tx(session, reason):
                yield session


async def _spend(code: str, verifier: str, context: audit.AuditContext) -> repo.LiveCode:
    """Find the live code, check the verifier and spend the code, in one transaction."""
    digest = code_digest(code)
    flow = digest.hex()
    await rate_limits.ensure_room('device_code_wrong', 'device_flow', flow, context=context)
    now = dt.datetime.now(dt.UTC)
    async with _redeem_tx() as session:
        found = await repo.lock_live_code(session, digest, now)
        if found is None:
            raise invalid_code()
        if not challenge_matches(verifier, found.challenge):
            await rate_limits.record_failure('device_code_wrong', 'device_flow', flow)
            raise invalid_code()
        await repo.use_code(session, digest, now)
    return found


async def redeem_code(code: str, verifier: str, context: audit.AuditContext) -> api_keys.CreatedKey:
    """Trade a code and its verifier for the phone's key. Every refusal is :func:`invalid_code`, except an
    address over its limit (429, ``too_many_attempts``)."""
    await rate_limits.count(
        'device_token_address',
        'device_token',
        rate_limits.address_key(context.ip),
        context=context,
    )
    spent = await _spend(code, verifier, context)
    actor = dataclasses.replace(context, actor_user_key=spent.user_key)
    return await make_device_key(spent.user_key, spent.device_name, actor)


async def make_device_key(
    user_key: int, device_name: str, actor: audit.AuditContext
) -> api_keys.CreatedKey:
    """The phone's key from a spent code (this browser path, or an approved pairing of
    ``device_pairing``): chapter 13's key service as the person, the four scopes, ``device_connected`` in the
    same transaction. A disabled or deleted person, or a refused key, is the one :func:`invalid_code`."""

    async def connected(session: AsyncSession, key_id: uuid.UUID) -> None:
        # the device's name and the key's public id only: never the code, the verifier or the secret
        await audit.record_in(
            session,
            'device_connected',
            'ok',
            actor,
            subject_user_key=user_key,
            detail={'device': device_name, 'key_id': str(key_id)},
        )

    try:
        return await api_keys.create_key(
            user_key,
            allowed_scopes=DEVICE_KEY_SCOPES,
            name=key_name(device_name),
            scopes=list(DEVICE_KEY_SCOPES),
            project_id=None,
            expires_at=None,
            context=actor,
            within=connected,
        )
    except api_keys.KeyRequestError:
        raise invalid_code() from None
    except DBAPIError as exc:
        if actor_refusal(exc) is None:  # not the refusal of a disabled or deleted person
            raise
        raise invalid_code() from None
