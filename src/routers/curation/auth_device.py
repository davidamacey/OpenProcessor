"""``POST /curation/auth/device/token``: the phone app trades its one-time code and PKCE verifier for its own
API key (chapter 16, lane L-DC; INTERFACE section 9a; RFC 8252 and RFC 7636).

A public route: the app has no session. The answer holds a secret, so beyond this host it needs HTTPS and it
is never cached (RFC 6749 section 5.1). Every refusal is one 401 ``device_code_invalid``. A thin adapter over
``src.services.accounts.device_connect``.
"""

from typing import Annotated

from fastapi import Depends, Request, Response

from src.core.auth import request_context
from src.routers.curation.account_api_keys import key_view
from src.routers.curation.auth import require_secure_transport
from src.routers.curation.projects import global_router
from src.schemas.curation.accounts import ApiKeyCreated
from src.schemas.curation.phone import DeviceTokenRequest
from src.services.accounts import device_connect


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
