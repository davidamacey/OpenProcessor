"""The signed-in person's sharing settings and the routes with no library.

``router`` is ``{U}`` = ``/curation/account`` (user groups, the people directory, email preferences);
``notifications_router`` is ``/curation/notifications`` (the unsubscribe routes of an email);
``server_router`` is ``/curation/server`` (the admin's remote-access check). Lanes L-UG and
L-EM append theirs; the remote-access check is L-EX's.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Annotated, Final

from fastapi import APIRouter, Depends, Query, Request, Response

from src.core.auth import Principal, PrincipalDep, request_context, require_session
from src.domain.share_words import (
    GROUP_REFUSAL_WORDS,
    MAX_GROUPS_PER_PERSON,
    PEOPLE_QUERY_MAX,
    SHARE_NOT_FOUND_WORDS,
)
from src.routers.curation._api_error import api_error
from src.routers.curation._server_settings_dep import ServerSettingsDep
from src.routers.curation.auth import iso
from src.schemas.curation.sharing import MAX_GROUP_MEMBERS
from src.schemas.curation.sharing_account import (
    GroupCreate,
    GroupEdit,
    GroupMembers,
    NotificationPrefs,
    NotificationPrefsPut,
    RemoteAccess,
    UnsubscribeView,
    UserGroup,
    UserGroups,
    UserPick,
    UserPicks,
)
from src.services.accounts import rate_limits
from src.services.sharing import directory, groups
from src.services.sharing.email import prefs
from src.services.sharing.remote_access import remote_access


if TYPE_CHECKING:
    from fastapi import HTTPException

    from src.schemas.curation.config_common import ErrorCode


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
    '/unsubscribe/{token}',
    status_code=200,
    response_class=Response,
    summary='Switch a kind of email off',
)
async def post_unsubscribe(token: str) -> Response:
    """The one-click unsubscribe of RFC 8058 (form body ``List-Unsubscribe=One-Click``, no cookie read). It never
    redirects, and a token nobody holds answers exactly as a known one does."""
    await prefs.unsubscribe(token)
    return Response(status_code=200)


SessionPrincipal = Annotated[Principal, Depends(require_session)]

_REFUSALS: Final[dict[str, tuple[int, ErrorCode]]] = {
    'group_not_found': (404, 'not_found'),
    'group_name_taken': (409, 'name_conflict'),
    'group_full': (422, 'validation_failed'),
    'too_many_groups': (409, 'validation_failed'),
    'unknown_member': (422, 'share_unknown_user'),
    'query_too_short': (422, 'validation_failed'),
}


def _refused(exc: groups.GroupRequestError | directory.PeopleRequestError) -> HTTPException:
    status, code = _REFUSALS[exc.code]
    words = GROUP_REFUSAL_WORDS[exc.code].format(
        members=MAX_GROUP_MEMBERS, groups=MAX_GROUPS_PER_PERSON
    )
    return api_error(status, code, words)


def _pick(pick: directory.Pick) -> UserPick:
    return UserPick(
        user_id=str(pick.user_id), display_name=pick.display_name, address_hint=pick.address_hint
    )


def _group(view: groups.GroupView) -> UserGroup:
    return UserGroup(
        group_id=str(view.group_id),
        name=view.name,
        n_members=len(view.members),
        members=[_pick(pick) for pick in view.members],
        created_at=iso(view.created_at) or '',
    )


def _user_key(principal: Principal) -> int:
    assert principal.user_key is not None  # a session always has a person
    return principal.user_key


@router.get('/groups', response_model=UserGroups)
async def list_groups(principal: SessionPrincipal) -> UserGroups:
    """The groups the signed-in person made, each with its people. No route lists another person's groups."""
    found = await groups.list_groups(_user_key(principal))
    return UserGroups(groups=[_group(view) for view in found])


@router.post('/groups', response_model=UserGroup, status_code=201)
async def create_group(body: GroupCreate, principal: SessionPrincipal) -> UserGroup:
    """Make a group and put people in it (active people only, by public id)."""
    try:
        return _group(await groups.create_group(_user_key(principal), body.name, body.user_ids))
    except groups.GroupRequestError as exc:
        raise _refused(exc) from exc


@router.patch('/groups/{group_id}', response_model=UserGroup)
async def rename_group(
    group_id: uuid.UUID, body: GroupEdit, principal: SessionPrincipal
) -> UserGroup:
    """Rename a group of the person's (404 for any other)."""
    try:
        return _group(await groups.rename_group(_user_key(principal), group_id, body.name))
    except groups.GroupRequestError as exc:
        raise _refused(exc) from exc


@router.delete('/groups/{group_id}', status_code=204)
async def delete_group(group_id: uuid.UUID, principal: SessionPrincipal) -> Response:
    """Delete a group; the albums shared with it are no longer shared with its people at their next request."""
    try:
        await groups.delete_group(_user_key(principal), group_id)
    except groups.GroupRequestError as exc:
        raise _refused(exc) from exc
    return Response(status_code=204)


@router.put('/groups/{group_id}/members', response_model=UserGroup)
async def set_group_members(
    group_id: uuid.UUID, body: GroupMembers, principal: SessionPrincipal
) -> UserGroup:
    """Make the group's people exactly this list. A person added later sees every album shared with the
    group at the next request."""
    try:
        return _group(await groups.set_members(_user_key(principal), group_id, body.user_ids))
    except groups.GroupRequestError as exc:
        raise _refused(exc) from exc


@router.get('/people', response_model=UserPicks)
async def find_people(
    request: Request,
    principal: SessionPrincipal,
    q: Annotated[str, Query(max_length=PEOPLE_QUERY_MAX)],
) -> UserPicks:
    """Active people whose display name starts with ``q`` (two characters or more; at most 20; a masked
    address beside each name, never a full one). Limited per person."""
    await rate_limits.count(
        'people_search_person', str(_user_key(principal)), context=request_context(request)
    )
    try:
        found = await directory.search(q)
    except directory.PeopleRequestError as exc:
        raise _refused(exc) from exc
    return UserPicks(picks=[_pick(pick) for pick in found])


@server_router.get('/remote_access', response_model=RemoteAccess)
async def get_remote_access(request: Request, server: ServerSettingsDep) -> RemoteAccess:
    """Can a share link be opened from outside the home network, and what is wrong if not (admin)."""
    return await remote_access(request_scheme=request.url.scheme, email=server.email)
