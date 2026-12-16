"""``/curation/account/...``: a signed-in person's own profile, password, sessions and security activity.

Every route is class ``session`` (a cookie session; a key is refused). Each is a thin adapter over
``src.services.accounts.account``; the person is always the principal, never a value of the request.
Step-up (``reauth_required``) is asked for a password change, an email change and ending another
session (INTERFACE section 6, ASVS 7.5).
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Annotated

from fastapi import Depends, Query, Request, Response

from src.core.auth import (
    Principal,
    PrincipalDep,
    clear_session_cookie,
    request_context,
    require_reauth,
    require_session,
)
from src.core.sign_in_settings import SignInLoaded
from src.domain.account_words import (
    ACCOUNT_REFUSALS,
    PIN_WORDS,
    SESSION_NOT_FOUND,
    SIGN_IN_METHOD_LABELS,
)
from src.routers.curation._account_views import audit_page, session_page
from src.routers.curation._api_error import api_error
from src.routers.curation._cursor_params import cursor_refused
from src.routers.curation.auth import iso, user_self
from src.routers.curation.projects import global_router
from src.schemas.curation.accounts import (
    AccountPageQuery,
    AccountPatch,
    AccountView,
    AuditPage,
    ElevationView,
    LabelledChoice,
    PasswordChange,
    PinSet,
    PinUnlock,
    SessionPage,
    UiPreferences,
    UiPreferencesPatch,
    UsageView,
)
from src.services.accounts import AccountRefusalError, account, pin, quota, ui_preferences
from src.services.curation.list_cursor import CursorError


if TYPE_CHECKING:
    from src.domain.account_records import SessionRecord

SessionOnly = Depends(require_session)
StepUp = Depends(require_reauth)
PageQ = Annotated[AccountPageQuery, Query()]


def _person(principal: Principal) -> int:
    """The person of a session principal (the route class guarantees one)."""
    if principal.user_key is None:
        raise AccountRefusalError(403, 'scope_missing')
    return principal.user_key


def _record(request: Request) -> SessionRecord:
    record: SessionRecord = request.state.session_record
    return record


async def _view(user_key: int) -> AccountView:
    snap = await account.snapshot(user_key)
    methods = [
        LabelledChoice(value=method, label=SIGN_IN_METHOD_LABELS[method])
        for method, present in (
            ('password', snap.user.password_hash is not None),
            ('passkey', snap.passkeys > 0),
            ('oidc', snap.oidc_linked),
        )
        if present
    ]
    return AccountView(
        user=user_self(snap.user, snap.passkeys),
        email_editable=not snap.oidc_linked,
        sign_in_methods=methods,
        created_at=iso(snap.user.created_at),
        last_sign_in_at=None
        if snap.user.last_sign_in_at is None
        else iso(snap.user.last_sign_in_at),
        password_changed_at=(
            None if snap.user.password_changed_at is None else iso(snap.user.password_changed_at)
        ),
    )


@global_router.get(
    '/account', response_model=AccountView, tags=['account'], dependencies=[SessionOnly]
)
async def get_account(principal: PrincipalDep) -> AccountView:
    """The signed-in person, how they can sign in and whether they may change their email."""
    user_key = _person(principal)
    return await _view(user_key)


@global_router.patch(
    '/account', response_model=AccountView, tags=['account'], dependencies=[SessionOnly]
)
async def patch_account(
    body: AccountPatch, request: Request, principal: PrincipalDep
) -> AccountView:
    """Change the name, and the email of a password account (step-up). An email another person uses is
    409 `email_taken`, the answer the admin create gives, and nothing is changed."""
    user_key = _person(principal)
    if body.email is not None:
        require_reauth(principal)
    await account.update_profile(
        _record(request),
        display_name=body.display_name,
        email=body.email,
        context=request_context(request),
    )
    return await _view(user_key)


@global_router.post(
    '/account/password',
    status_code=204,
    tags=['account'],
    dependencies=[SessionOnly, StepUp],
)
async def change_password(body: PasswordChange, request: Request, loaded: SignInLoaded) -> Response:
    """A new password; every other session ends."""
    await account.change_password(
        _record(request),
        body.current_password,
        body.new_password,
        request_context(request),
        loaded.settings.sign_in.password_min_length,
    )
    return Response(status_code=204)


@global_router.get(
    '/account/sessions', response_model=SessionPage, tags=['account'], dependencies=[SessionOnly]
)
async def list_sessions(request: Request, principal: PrincipalDep, page: PageQ) -> SessionPage:
    """The person's live sessions, the one making this request marked."""
    user_key = _person(principal)
    try:
        found = await account.list_sessions(user_key, cursor=page.cursor, limit=page.limit)
    except CursorError as exc:
        raise cursor_refused(exc) from exc
    return session_page(found, _record(request).id)


@global_router.post(
    '/account/sessions/revoke_others',
    status_code=204,
    tags=['account'],
    dependencies=[SessionOnly, StepUp],
)
async def revoke_other_sessions(request: Request) -> Response:
    """End every session but this one."""
    await account.revoke_others(_record(request), request_context(request))
    return Response(status_code=204)


@global_router.delete(
    '/account/sessions/{session_id}', status_code=204, tags=['account'], dependencies=[SessionOnly]
)
async def revoke_session(
    session_id: uuid.UUID, request: Request, principal: PrincipalDep
) -> Response:
    """End one of the person's sessions. This one signs them out; another needs step-up."""
    record = _record(request)
    if session_id != record.id:
        require_reauth(principal)
    if not await account.revoke_one(record, session_id, request_context(request)):
        raise api_error(404, 'not_found', SESSION_NOT_FOUND)
    answer = Response(status_code=204)
    if session_id == record.id:
        clear_session_cookie(answer)
    return answer


@global_router.get(
    '/account/activity', response_model=AuditPage, tags=['account'], dependencies=[SessionOnly]
)
async def account_activity(principal: PrincipalDep, page: PageQ) -> AuditPage:
    """The security events about this person, newest first."""
    user_key = _person(principal)
    try:
        found = await account.activity(user_key, cursor=page.cursor, limit=page.limit)
    except CursorError as exc:
        raise cursor_refused(exc) from exc
    return audit_page(found, name_subject=False)


@global_router.get(
    '/account/usage', response_model=UsageView, tags=['account'], dependencies=[SessionOnly]
)
async def account_usage(principal: PrincipalDep) -> UsageView:
    """What this person has uploaded of the space they may use, with the sentence to show."""
    found = await quota.usage(_person(principal))
    return UsageView(
        used_bytes=found.used_bytes,
        quota_bytes=found.quota_bytes,
        bytes_left=found.bytes_left,
        fraction=found.fraction,
        sentence=found.sentence,
    )


@global_router.get(
    '/account/ui_preferences',
    response_model=UiPreferences,
    tags=['account'],
    dependencies=[SessionOnly],
)
async def get_ui_preferences(principal: PrincipalDep) -> UiPreferences:
    """How the screens look to this person on every device: the tile size of each family of grids and the
    sidebar groups they folded. A choice never made is the default."""
    return await ui_preferences.read(_person(principal))


@global_router.patch(
    '/account/ui_preferences',
    response_model=UiPreferences,
    tags=['account'],
    dependencies=[SessionOnly],
)
async def patch_ui_preferences(body: UiPreferencesPatch, principal: PrincipalDep) -> UiPreferences:
    """Change the keys named in the body; every other keeps its value. 422 for a key outside the list, a tile
    rung outside 0 to 4 or an empty change."""
    return await ui_preferences.change(_person(principal), body)


def _elevation(state: pin.Elevation) -> ElevationView:
    shut = state.elevated_until is None
    return ElevationView(
        elevated=not shut,
        elevated_until=None if state.elevated_until is None else iso(state.elevated_until),
        seconds_left=state.seconds_left,
        sentence=ACCOUNT_REFUSALS['locked_folder_locked'] if shut else None,
    )


@global_router.put(
    '/account/pin', status_code=204, tags=['account'], dependencies=[SessionOnly, StepUp]
)
async def set_pin(body: PinSet, request: Request) -> Response:
    """Set or reset the PIN of the locked folder (step-up). Locked photos stay locked; the folder shuts on every
    session."""
    await pin.set_pin(_record(request), body.pin, request_context(request))
    return Response(status_code=204)


@global_router.post(
    '/account/locked/unlock',
    response_model=ElevationView,
    tags=['account'],
    dependencies=[SessionOnly],
)
async def unlock_locked_folder(body: PinUnlock, request: Request) -> ElevationView:
    """Open the locked folder on this session for 15 minutes of use (at most 60). 409 `pin_not_set`, 403
    `pin_wrong`, 429 after 5 wrong tries in 15 minutes; after 15 in all, `pin_wrong` says to sign in again."""
    try:
        state = await pin.unlock(_record(request), body.pin, request_context(request))
    except pin.PinNeedsSignInError:
        raise api_error(403, 'pin_wrong', PIN_WORDS['sign_in_again']) from None
    return _elevation(state)


@global_router.post(
    '/account/locked/lock',
    response_model=ElevationView,
    tags=['account'],
    dependencies=[SessionOnly],
)
async def lock_locked_folder(request: Request) -> ElevationView:
    """Shut the locked folder on this session now."""
    return _elevation(await pin.lock(_record(request)))
