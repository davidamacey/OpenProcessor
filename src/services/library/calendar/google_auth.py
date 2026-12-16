"""Google sign-in: the authorisation address, the one-time state and the code exchange.

The flow is Google's OAuth 2.0 for desktop apps with PKCE and the loopback redirect
(https://developers.google.com/identity/protocols/oauth2/native-app): ``start`` builds the consent
address (``access_type=offline`` and ``prompt=consent`` so a refresh token always comes, ``S256``
challenge) and keeps the PKCE verifier with the state in Valkey for ten minutes. ``complete`` takes the
address the browser was sent back to (from Cropwright's root page, or pasted by a person whose browser
is on another machine), reads the state once with ``GETDEL``
(https://valkey.io/commands/getdel/), checks that it belongs to the route's project and exchanges the code.

The state is ``"<project slug>.<32 random bytes, URL-safe>"``: a slug holds no ``.``, so the return handler
reads the slug before the first dot. A state is used once: a second ``complete`` with it, an expired or an
invented one is ``400 oauth_state_invalid``. A state of another project is refused before Valkey is
asked, so it cannot be burnt from here.

No database session is open in this module. The Google libraries block, so each call to them runs in a
thread. Nothing here logs the address, the code, the verifier or a token.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import secrets
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal
from urllib.parse import parse_qs, urlsplit

import redis

from src.config.library_secrets import redirect_uri as loopback_redirect_uri
from src.core.logging import get_logger
from src.core.request_origin import current_origin
from src.services.library.calendar import google_api, grants
from src.services.library.calendar.client_keys import (
    GoogleClient,
    GoogleClientError,
    read_google_client,
)
from src.services.rejections import rejection
from src.services.resource_links import valkey_client


if TYPE_CHECKING:
    from src.core.exceptions import RequestRejectedError

logger = get_logger(__name__)

STATE_TTL_S: Final = 600
STATE_KEY_PREFIX: Final = 'op:calendar_oauth:'
STATE_BYTES: Final = 32
LOOPBACK_HOSTS: Final = frozenset({'localhost', '127.0.0.1', '[::1]'})


@dataclass(frozen=True)
class SignInState:
    """What ``start`` kept for ``complete``."""

    slug: str
    code_verifier: str
    redirect_uri: str
    account_id: str | None


@dataclass(frozen=True)
class Return:
    """The parts of the address Google sent the person back to."""

    state: str
    code: str | None
    error: str | None
    scopes: frozenset[str] | None


def invalid_state() -> RequestRejectedError:
    return rejection(
        400,
        'oauth_state_invalid',
        'this sign-in has expired or was already used: start the connection again',
    )


def _state_key(state: str) -> str:
    return f'{STATE_KEY_PREFIX}{state}'


def slug_of(state: str) -> str:
    """The project slug a state begins with (everything before the first dot)."""
    return state.split('.', 1)[0]


async def client_or_refuse() -> GoogleClient:
    """The owner's Google client, or ``409 google_client_missing`` (fail closed)."""
    try:
        client = await asyncio.to_thread(read_google_client)
    except GoogleClientError as exc:
        raise rejection(409, 'google_client_missing', str(exc)) from None
    if client is None:
        raise rejection(
            409,
            'google_client_missing',
            'no Google client is set up: the owner places google_oauth_client.json in the library secrets',
        )
    return client


def browser_hint() -> Literal['loopback', 'paste']:
    """Whether the person's browser can reach the loopback redirect: it can when it is on the machine
    that runs Cropwright (the request came to a loopback name), else the address is pasted back."""
    origin = current_origin()
    return 'loopback' if origin is not None and origin.host in LOOPBACK_HOSTS else 'paste'


async def begin(slug: str, account_id: str | None) -> tuple[str, str, str, dt.datetime]:
    """Start a sign-in. Returns ``(address, state, redirect_uri, expires_at)``.

    Raises:
        RequestRejectedError: ``409 google_client_missing``; ``503 calendar_state_unavailable``.
    """
    client = await client_or_refuse()
    state = f'{slug}.{secrets.token_urlsafe(STATE_BYTES)}'
    redirect = loopback_redirect_uri()
    address, verifier = await asyncio.to_thread(
        google_api.authorization_url, client, redirect, state
    )
    kept = SignInState(slug, verifier, redirect, account_id)
    await _keep(state, kept)
    expires = dt.datetime.now(dt.UTC) + dt.timedelta(seconds=STATE_TTL_S)
    return address, state, redirect, expires


async def _keep(state: str, kept: SignInState) -> None:
    valkey = valkey_client()
    try:
        await valkey.set(
            _state_key(state),
            json.dumps(
                {
                    'slug': kept.slug,
                    'verifier': kept.code_verifier,
                    'redirect': kept.redirect_uri,
                    'account_id': kept.account_id,
                }
            ),
            ex=STATE_TTL_S,
        )
    except (redis.RedisError, OSError):
        logger.warning('calendar_oauth_state_unavailable')
        raise rejection(
            503,
            'calendar_state_unavailable',
            'the sign-in could not be started: the queue store did not answer',
        ) from None
    finally:
        await valkey.aclose()


def parse_return(redirected_url: str) -> Return:
    """The state, code, error and granted scopes of a redirect address.

    Raises:
        RequestRejectedError: ``400 oauth_state_invalid`` when the text is no address, or holds no state.
    """
    try:
        query = parse_qs(urlsplit(redirected_url.strip()).query)
    except ValueError:
        raise invalid_state() from None

    def one(name: str) -> str | None:
        values = query.get(name)
        return values[0] if values and len(values) == 1 and values[0] else None

    state = one('state')
    if state is None:
        raise invalid_state()
    granted = one('scope')
    return Return(
        state=state,
        code=one('code'),
        error=one('error'),
        scopes=None if granted is None else frozenset(granted.split()),
    )


async def consume_state(state: str, slug: str) -> SignInState:
    """Read the state once (``GETDEL``) and check it is this project's.

    Raises:
        RequestRejectedError: ``400 oauth_state_invalid`` for an unknown, used, expired or foreign state;
            ``503 calendar_state_unavailable`` when Valkey does not answer.
    """
    if slug_of(state) != slug:
        raise invalid_state()
    valkey = valkey_client()
    try:
        raw = await valkey.getdel(_state_key(state))
    except (redis.RedisError, OSError):
        logger.warning('calendar_oauth_state_unavailable')
        raise rejection(
            503,
            'calendar_state_unavailable',
            'the sign-in could not be completed: the queue store did not answer',
        ) from None
    finally:
        await valkey.aclose()
    if raw is None:
        raise invalid_state()
    try:
        stored = json.loads(raw)
        kept = SignInState(
            stored['slug'], stored['verifier'], stored['redirect'], stored.get('account_id')
        )
    except (ValueError, KeyError, TypeError):
        raise invalid_state() from None
    if kept.slug != slug:
        raise invalid_state()
    return kept


def refuse_missing_scopes(granted: frozenset[str] | None) -> None:
    """``400 oauth_scope_missing`` when the person left a required scope out."""
    if granted is None:
        return
    absent = google_api.missing_scopes(granted)
    if absent:
        raise rejection(
            400,
            'oauth_scope_missing',
            'read access to the calendar list and to events is needed: connect again and keep both boxes ticked',
        )


async def exchange(client: GoogleClient, kept: SignInState, code: str) -> google_api.TokenGrant:
    """Trade ``code`` for the refresh token (in a thread, with timeouts) and check the scopes.

    Raises:
        RequestRejectedError: ``400 oauth_scope_missing`` (the grant is revoked at Google again,
            unless another stored account holds the same person: :mod:`grants`);
            ``502 oauth_exchange_failed`` when Google refuses the code or does not answer.
    """
    try:
        grant = await asyncio.to_thread(
            google_api.exchange_code, client, kept.redirect_uri, kept.code_verifier, code
        )
    except google_api.GoogleError as exc:
        logger.warning('calendar_oauth_exchange_failed', kind=exc.kind)
        raise rejection(
            502,
            'oauth_exchange_failed',
            'Google did not accept the sign-in; start the connection again',
        ) from None
    if google_api.missing_scopes(grant.scopes):
        await grants.revoke_unless_held(grant.subject, grant.refresh_token)
        refuse_missing_scopes(grant.scopes)
    return grant


def refuse_cancelled(error: str) -> RequestRejectedError:
    """The refusal for a sign-in the person cancelled (``access_denied``) or Google refused."""
    if error == 'access_denied':
        return rejection(
            400, 'oauth_cancelled', 'the Google sign-in was canceled; nothing was connected'
        )
    return rejection(502, 'oauth_exchange_failed', 'Google ended the sign-in without a code')
