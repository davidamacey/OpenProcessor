"""The signed-in person's sharing settings and the routes with no library.

``router`` is ``{U}`` = ``/curation/account`` (user groups, the people directory, email preferences);
``notifications_router`` is ``/curation/notifications`` (the unsubscribe routes of an email);
``server_router`` is ``/curation/server`` (the admin's remote-access check). No route yet: lanes L-UG,
L-EM and L-EX append theirs.
"""

from __future__ import annotations

from fastapi import APIRouter


router = APIRouter(prefix='/account', tags=['Sharing: account'])
notifications_router = APIRouter(prefix='/notifications', tags=['Sharing: email'])
server_router = APIRouter(prefix='/server', tags=['Sharing: remote access'])
