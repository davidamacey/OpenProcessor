"""The signed-in person's sharing settings and the routes with no library.

``router`` is ``{U}`` = ``/curation/account`` (user groups, the people directory, email preferences);
``notifications_router`` is ``/curation/notifications`` (the unsubscribe routes of an email);
``server_router`` is ``/curation/server`` (the admin's remote-access check). Lanes L-UG and
L-EM append theirs; the remote-access check is L-EX's.
"""

from __future__ import annotations

from fastapi import APIRouter, Request

from src.schemas.curation.sharing_account import RemoteAccess
from src.services.sharing.remote_access import remote_access


router = APIRouter(prefix='/account', tags=['Sharing: account'])
notifications_router = APIRouter(prefix='/notifications', tags=['Sharing: email'])
server_router = APIRouter(prefix='/server', tags=['Sharing: remote access'])


@server_router.get('/remote_access', response_model=RemoteAccess)
async def get_remote_access(request: Request) -> RemoteAccess:
    """Can a share link be opened from outside the home network, and what is wrong if not (admin)."""
    return await remote_access(request_scheme=request.url.scheme)
