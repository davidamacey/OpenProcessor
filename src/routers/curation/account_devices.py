"""``POST /curation/account/devices/connect``: the person, signed in on the web page and freshly confirmed,
hands the phone app its one-time code (chapter 16, lane L-DC; INTERFACE section 9a). The pairing routes
(``/account/devices/pairings``...) let the same person approve a phone from the computer already signed in
(RFC 8628 shape; ``src.services.accounts.device_pairing``): making a pairing and a verdict need step-up.

A session route: a key can make no code. Step-up and, beyond this host, HTTPS are required (the answer holds
the code). A thin adapter over ``src.services.accounts.device_connect``.
"""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import Depends, Request, Response

from src.core.auth import Principal, PrincipalDep, request_context, require_reauth
from src.domain.account_words import KEY_REQUEST_WORDS
from src.routers.curation._api_error import api_error
from src.routers.curation.auth import require_secure_transport
from src.routers.curation.projects import global_router
from src.schemas.curation.phone import (
    DeviceConnectAnswer,
    DeviceConnectRequest,
    PhonePairing,
    PhonePairingRequest,
    PhonePairingStarted,
)
from src.services.accounts import device_connect, device_pairing


FreshPrincipal = Annotated[Principal, Depends(require_reauth)]
SecureTransport = Annotated[None, Depends(require_secure_transport)]


@global_router.post(
    '/account/devices/connect', response_model=DeviceConnectAnswer, tags=['account']
)
async def connect_device(
    body: DeviceConnectRequest,
    request: Request,
    principal: FreshPrincipal,
    _secure: SecureTransport,
) -> DeviceConnectAnswer:
    """Make a one-time code for the person's own library and answer the address that opens the app."""
    assert principal.user_key is not None  # a session always has a person
    try:
        redirect = await device_connect.issue_code(
            principal.user_key,
            project_slug=body.project,
            device_name=body.device_name,
            platform=body.platform,
            challenge=body.challenge,
            state=body.state,
            context=request_context(request),
        )
    except device_connect.LibraryNotOwnedError:
        raise api_error(404, 'project_not_found', KEY_REQUEST_WORDS['library_not_found']) from None
    return DeviceConnectAnswer(redirect=redirect)


# --- pairing: approve a phone on this signed-in computer (plan docs/design/phone_approve_connect_plan.md) ---


def _pairing_view(pairing_id: uuid.UUID, view: device_pairing.PairingView) -> PhonePairing:
    return PhonePairing(
        pairing_id=str(pairing_id),
        state=view.state,
        device_name=view.device_name,
        platform=view.platform,
        expires_at=view.expires_at.isoformat(),
        poll_after_s=device_pairing.COMPUTER_POLL_SECONDS,
    )


@global_router.post(
    '/account/devices/pairings', response_model=PhonePairingStarted, tags=['account']
)
async def start_pairing(
    body: PhonePairingRequest,
    request: Request,
    response: Response,
    principal: FreshPrincipal,
    _secure: SecureTransport,
) -> PhonePairingStarted:
    """Make a pairing for the person's own library; its one-time code goes into the QR code."""
    assert principal.user_key is not None  # a session always has a person
    try:
        started = await device_pairing.start(
            principal.user_key, body.project, request_context(request)
        )
    except device_connect.LibraryNotOwnedError:
        raise api_error(404, 'project_not_found', KEY_REQUEST_WORDS['library_not_found']) from None
    response.headers['Cache-Control'] = 'no-store'
    return PhonePairingStarted(
        pairing_id=str(started.pairing_id),
        state='open',
        device_name=None,
        platform=None,
        expires_at=started.expires_at.isoformat(),
        poll_after_s=device_pairing.COMPUTER_POLL_SECONDS,
        code=started.code,
    )


@global_router.get(
    '/account/devices/pairings/{pairing_id}', response_model=PhonePairing, tags=['account']
)
async def get_pairing(pairing_id: uuid.UUID, principal: PrincipalDep) -> PhonePairing:
    """Where the person's pairing stands; 404 ``pairing_not_found`` for any other."""
    assert principal.user_key is not None
    return _pairing_view(pairing_id, await device_pairing.status(principal.user_key, pairing_id))


async def _decide(
    pairing_id: uuid.UUID, request: Request, principal: Principal, *, approve: bool
) -> PhonePairing:
    assert principal.user_key is not None
    view = await device_pairing.decide(
        principal.user_key, pairing_id, approve=approve, context=request_context(request)
    )
    return _pairing_view(pairing_id, view)


@global_router.post(
    '/account/devices/pairings/{pairing_id}/approve',
    response_model=PhonePairing,
    tags=['account'],
)
async def approve_pairing(
    pairing_id: uuid.UUID, request: Request, principal: FreshPrincipal
) -> PhonePairing:
    """Let the named phone that claimed the pairing collect its key. 409 ``pairing_not_waiting`` otherwise."""
    return await _decide(pairing_id, request, principal, approve=True)


@global_router.post(
    '/account/devices/pairings/{pairing_id}/deny', response_model=PhonePairing, tags=['account']
)
async def deny_pairing(
    pairing_id: uuid.UUID, request: Request, principal: FreshPrincipal
) -> PhonePairing:
    """Turn the phone away: its next poll answers ``access_denied``."""
    return await _decide(pairing_id, request, principal, approve=False)
