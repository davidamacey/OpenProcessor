"""The signed-in person's sharing settings and the routes with no library.

``router`` is ``{U}`` = ``/curation/account`` (user groups, the people directory, email preferences);
``notifications_router`` is ``/curation/notifications`` (the unsubscribe routes of an email);
``server_router`` is ``/curation/server`` (the admin's remote-access check). Lanes L-UG and
L-EM append theirs; the remote-access check is L-EX's.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request, Response

from src.core.auth import Principal, PrincipalDep, require_session
from src.domain.share_words import SHARE_NOT_FOUND_WORDS
from src.routers.curation._api_error import api_error
from src.schemas.curation.sharing_account import (
    NotificationPrefs,
    NotificationPrefsPut,
    RemoteAccess,
    UnsubscribeView,
)
from src.services.sharing.email import prefs
from src.services.sharing.remote_access import remote_access


router = APIRouter(prefix='/account', tags=['Sharing: account'])
notifications_router = APIRouter(prefix='/notifications', tags=['Sharing: email'])
server_router = APIRouter(prefix='/server', tags=['Sharing: remote access'])
SessionOnly = Depends(require_session)


def _person(principal: Principal) -> int:
    if principal.user_key is None:
        raise api_error(404, 'share_not_found', SHARE_NOT_FOUND_WORDS)
    return principal.user_key


@router.get(
    '/notifications',
    response_model=NotificationPrefs,
    dependencies=[SessionOnly],
    summary='Which emails the signed-in person gets',
)
async def get_notifications(principal: PrincipalDep) -> NotificationPrefs:
    """Every kind of email with the person's choice (all on until turned off) and whether the server can send."""
    return await prefs.read(_person(principal))


@router.put(
    '/notifications',
    response_model=NotificationPrefs,
    dependencies=[SessionOnly],
    summary='Turn kinds of email on or off',
)
async def put_notifications(
    body: NotificationPrefsPut, principal: PrincipalDep
) -> NotificationPrefs:
    """Set the kinds named; a kind not named stays as it is."""
    return await prefs.change(_person(principal), body)


@notifications_router.get(
    '/unsubscribe/{token}',
    response_model=UnsubscribeView,
    summary='What an unsubscribe link switches off',
)
async def get_unsubscribe(token: str) -> UnsubscribeView:
    """The confirmation page's data: the kind the token belongs to. An unknown token is the one 404."""
    found = await prefs.view_of(token)
    if found is None:
        raise api_error(404, 'share_not_found', SHARE_NOT_FOUND_WORDS)
    return found


@notifications_router.post(
    '/unsubscribe/{token}', status_code=200, summary='Switch a kind of email off'
)
async def post_unsubscribe(token: str) -> Response:
    """The one-click unsubscribe of RFC 8058 (form body ``List-Unsubscribe=One-Click``, no cookie read). It never
    redirects, and a token nobody holds answers exactly as a known one does."""
    await prefs.unsubscribe(token)
    return Response(status_code=200)


@server_router.get('/remote_access', response_model=RemoteAccess)
async def get_remote_access(request: Request) -> RemoteAccess:
    """Can a share link be opened from outside the home network, and what is wrong if not (admin)."""
    return await remote_access(request_scheme=request.url.scheme)
