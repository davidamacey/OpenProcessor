"""``POST /curation/account/devices/connect``: the person, signed in on the web page and freshly confirmed,
hands the phone app its one-time code (chapter 16, lane L-DC; INTERFACE section 9a).

A session route: a key can make no code. Step-up and, beyond this host, HTTPS are required (the answer holds
the code). A thin adapter over ``src.services.accounts.device_connect``.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request

from src.core.auth import Principal, request_context, require_reauth
from src.domain.account_words import KEY_REQUEST_WORDS
from src.routers.curation._api_error import api_error
from src.routers.curation.auth import require_secure_transport
from src.routers.curation.projects import global_router
from src.schemas.curation.phone import DeviceConnectAnswer, DeviceConnectRequest
from src.services.accounts import device_connect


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
