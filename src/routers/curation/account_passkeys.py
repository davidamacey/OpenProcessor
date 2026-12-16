"""``/curation/account/passkeys``: a person's own passkeys (chapter 13, lane L-PK).

Every route is class ``session`` (a key is refused, INTERFACE section 6). Adding one takes a fresh
step-up, asked at the options so a person is not sent to their authenticator and then refused. The
ceremony's relying party is the host of the request's ``Origin`` (``src.services.accounts.passkeys``).
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Annotated

from fastapi import Depends, HTTPException, Query, Request, Response

from src.core.auth import Principal, request_context, require_reauth, require_session
from src.core.sign_in_settings import SignInLoaded
from src.domain.access import MAX_PAGE
from src.domain.account_words import PASSKEY_WORDS
from src.domain.video_track_time import iso_utc
from src.domain.wire_ids import parse_dashed
from src.routers.curation._api_error import api_error
from src.routers.curation._cursor_params import CursorQ, cursor_refused
from src.routers.curation.projects import global_router
from src.schemas.curation.accounts import (
    PasskeyOptions,
    PasskeyPage,
    PasskeyPatch,
    PasskeyVerifyRequest,
    PasskeyView,
)
from src.services.accounts import AccountRefusalError, passkeys


if TYPE_CHECKING:
    from src.domain.account_records import PasskeyRecord

SessionPrincipal = Annotated[Principal, Depends(require_session)]


def stepped_up(principal: SessionPrincipal) -> Principal:
    """A cookie session whose person confirmed their password or passkey in the last 10 minutes."""
    return require_reauth(principal)


SteppedUp = Annotated[Principal, Depends(stepped_up)]


def _keys(principal: Principal) -> tuple[int, int]:
    if principal.user_key is None or principal.session_key is None:
        raise AccountRefusalError(403, 'scope_missing')
    return principal.user_key, principal.session_key


def passkey_view(row: PasskeyRecord) -> PasskeyView:
    return PasskeyView(
        passkey_id=str(row.id),
        name=row.name,
        created_at=iso_utc(row.created_at),
        last_used_at=None if row.last_used_at is None else iso_utc(row.last_used_at),
        transports=row.transports,
        backed_up=row.backed_up,
        synced_label=PASSKEY_WORDS['synced'] if row.backed_up else None,
    )


@global_router.post('/account/passkeys/options', response_model=PasskeyOptions, tags=['account'])
async def passkey_register_options(request: Request, principal: SteppedUp) -> PasskeyOptions:
    """The browser's options for adding a passkey to this account."""
    user_key, session_key = _keys(principal)
    ceremony = await passkeys.registration_options(
        user_key, session_key, request.headers.get('origin'), request_context(request)
    )
    return PasskeyOptions(flow_id=str(ceremony.flow_id), options=ceremony.options)


@global_router.post('/account/passkeys', response_model=PasskeyView, tags=['account'])
async def passkey_register(
    body: PasskeyVerifyRequest, request: Request, principal: SteppedUp
) -> PasskeyView:
    """Verify what the authenticator made and store the passkey."""
    user_key, session_key = _keys(principal)
    row = await passkeys.register(
        user_key,
        session_key,
        body.flow_id,
        body.credential,
        request.headers.get('origin'),
        request_context(request),
    )
    return passkey_view(row)


def _passkey_id(raw: str) -> uuid.UUID:
    parsed = parse_dashed(raw)
    if parsed is None:
        raise _not_found()
    return parsed


def _not_found() -> HTTPException:
    return api_error(404, 'not_found', 'That passkey does not exist.')


@global_router.get('/account/passkeys', response_model=PasskeyPage, tags=['account'])
async def passkey_list(
    principal: SessionPrincipal,
    cursor: CursorQ = None,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE)] = 50,
) -> PasskeyPage:
    """The person's passkeys, oldest first."""
    user_key, _ = _keys(principal)
    try:
        rows, next_cursor = await passkeys.list_page(user_key, limit=limit, cursor=cursor)
    except ValueError as exc:
        raise cursor_refused(exc) from None
    return PasskeyPage(
        passkeys=[passkey_view(r) for r in rows],
        next_cursor=next_cursor,
        sync_help=PASSKEY_WORDS['sync_help'],
    )


@global_router.patch('/account/passkeys/{passkey_id}', response_model=PasskeyView, tags=['account'])
async def passkey_rename(
    passkey_id: str, body: PasskeyPatch, principal: SessionPrincipal
) -> PasskeyView:
    """Rename one of the person's passkeys."""
    user_key, _ = _keys(principal)
    try:
        return passkey_view(await passkeys.rename(user_key, _passkey_id(passkey_id), body.name))
    except passkeys.PasskeyNotFoundError:
        raise _not_found() from None


@global_router.delete('/account/passkeys/{passkey_id}', status_code=204, tags=['account'])
async def passkey_remove(
    passkey_id: str, request: Request, principal: SteppedUp, loaded: SignInLoaded
) -> Response:
    """Remove a passkey (after a fresh confirmation), unless it is the only way to sign in."""
    user_key, _ = _keys(principal)
    try:
        await passkeys.remove(
            user_key, _passkey_id(passkey_id), request_context(request), loaded.settings.sign_in
        )
    except passkeys.PasskeyNotFoundError:
        raise _not_found() from None
    return Response(status_code=204)
