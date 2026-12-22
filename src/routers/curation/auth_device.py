"""``POST /curation/auth/device/token``: the phone app trades its one-time code and PKCE verifier for its own
API key (chapter 16, lane L-DC; INTERFACE section 9a; RFC 8252 and RFC 7636).

A public route: the app has no session. The answer holds a secret, so beyond this host it needs HTTPS and it
is never cached (RFC 6749 section 5.1). Every refusal is one 401 ``device_code_invalid``. A thin adapter over
``src.services.accounts.device_connect``; the ``/auth/device/pairing/*`` routes are the phone's side of a pairing
(``src.services.accounts.device_pairing``, RFC 8628 section 3.5 answers while it waits).

``DELETE /auth/device/key`` is the other end of a key's life: the key that signed the request ends itself, for
a phone that signs out with no device row to forget (RFC 7009's rule that a holder may revoke its own token).
"""

from typing import Annotated

from fastapi import Depends, Request, Response

from src.core.auth import PrincipalDep, request_context
from src.routers.curation.account_api_keys import key_view
from src.routers.curation.auth import require_secure_transport
from src.routers.curation.projects import global_router
from src.schemas.curation.accounts import ApiKeyCreated
from src.schemas.curation.phone import (
    DevicePairingClaim,
    DevicePairingCode,
    DevicePairingPreview,
    DeviceTokenRequest,
)
from src.services.accounts import AccountRefusalError, api_keys, device_connect, device_pairing


SecureTransport = Annotated[None, Depends(require_secure_transport)]


@global_router.post('/auth/device/token', response_model=ApiKeyCreated, tags=['auth'])
async def device_token(
    body: DeviceTokenRequest, request: Request, response: Response, _secure: SecureTransport
) -> ApiKeyCreated:
    """The phone's key; its secret is in this answer once and nowhere else."""
    made = await device_connect.redeem_code(body.code, body.code_verifier, request_context(request))
    response.headers['Cache-Control'] = 'no-store'
    response.headers['Pragma'] = 'no-cache'
    return ApiKeyCreated(key=key_view(made.key), secret=made.secret)


# --- the phone's side of a pairing the signed-in computer made (src.services.accounts.device_pairing) ---


@global_router.post(
    '/auth/device/pairing/preview', response_model=DevicePairingPreview, tags=['auth']
)
async def pairing_preview(
    body: DevicePairingCode, request: Request, _secure: SecureTransport
) -> DevicePairingPreview:
    """Whose account and which library an open pairing joins, for the phone to show before it asks."""
    found = await device_pairing.preview(body.code, request_context(request))
    return DevicePairingPreview(account=found.account, library=found.library, project=found.slug)


@global_router.post('/auth/device/pairing/claim', status_code=204, tags=['auth'])
async def pairing_claim(
    body: DevicePairingClaim, request: Request, _secure: SecureTransport
) -> Response:
    """Ask to join: the computer then shows this phone's name. One claim per code; any other is the one 401."""
    await device_pairing.claim(
        body.code,
        device_name=body.device_name,
        platform=body.platform,
        challenge=body.challenge,
        context=request_context(request),
    )
    return Response(status_code=204)


@global_router.post('/auth/device/pairing/token', response_model=ApiKeyCreated, tags=['auth'])
async def pairing_token(
    body: DeviceTokenRequest, request: Request, response: Response, _secure: SecureTransport
) -> ApiKeyCreated:
    """The phone's key once the computer approved it; until then 400 ``authorization_pending`` (or
    ``slow_down``, ``access_denied``, ``expired_token``; RFC 8628 section 3.5)."""
    made = await device_pairing.poll(body.code, body.code_verifier, request_context(request))
    response.headers['Cache-Control'] = 'no-store'
    response.headers['Pragma'] = 'no-cache'
    return ApiKeyCreated(key=key_view(made.key), secret=made.secret)


@global_router.delete('/auth/device/key', status_code=204, tags=['auth'])
async def end_device_key(request: Request, principal: PrincipalDep) -> Response:
    """The key that signed this request ends itself: a phone's sign-out when there is no device row to forget
    (it left its library with `keep_key`, or never registered). No id is taken, so no other key can be named.
    Any live key of a person may ask, whatever its scopes; a browser session, a service key and a job's key
    are refused (403 `scope_missing`). An ended key answers 401 as every ended key does, so a repeat after a
    lost answer says the key is gone."""
    if principal.kind != 'user' or principal.user_key is None or principal.api_key_id is None:
        raise AccountRefusalError(403, 'scope_missing')
    try:
        await api_keys.revoke_key(
            principal.user_key, principal.api_key_id, request_context(request)
        )
    except api_keys.KeyRequestError as exc:
        if exc.code != 'key_not_found':  # ended between the key check and here: it is done
            raise
    return Response(status_code=204)
