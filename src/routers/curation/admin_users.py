"""``/curation/admin/users...`` and ``/curation/admin/audit``: an administrator's people and the audit log.

Class ``admin`` for every route (``authenticate`` has enforced it); every write also asks for step-up
(INTERFACE section 6). Thin adapters over ``src.services.accounts.admin``. The install owner is
protected: no role, state, deletion, setup link or session-ending act reaches them (409
``owner_protected``). Source folders are ``admin_source_roots.py`` (membership); the quota field's
handling beyond storing it is the quota lane's.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import TYPE_CHECKING, Annotated, Literal

from fastapi import Depends, Query, Request, Response

from src.core.auth import request_context, require_reauth
from src.domain.account_words import (
    DELETE_BLOCKED,
    PERSON_NOT_FOUND,
    ROLE_LABELS,
    USER_STATE_LABELS,
)
from src.domain.share_words import EMAIL_NOT_SET_UP
from src.domain.wire_ids import parse_dashed
from src.routers.curation._account_views import audit_page, session_page
from src.routers.curation._api_error import api_error
from src.routers.curation._cursor_params import cursor_refused
from src.routers.curation.auth import iso
from src.routers.curation.projects import global_router
from src.schemas.curation.accounts import (
    AccountPageQuery,
    AuditPage,
    AuditQuery,
    LabelledChoice,
    SessionPage,
)
from src.schemas.curation.admin_accounts import (
    AdminUserCreate,
    AdminUserCreated,
    AdminUserPage,
    AdminUserPatch,
    AdminUsersQuery,
    AdminUserView,
    SetupLinkAnswer,
)
from src.services.accounts import account, admin, deletion
from src.services.curation.list_cursor import CursorError


if TYPE_CHECKING:
    from src.services.accounts.setup_links import IssuedLink

StepUp = Depends(require_reauth)
PageQ = Annotated[AccountPageQuery, Query()]
ROLE_OPTIONS = [LabelledChoice(value=role, label=label) for role, label in ROLE_LABELS.items()]
STATE_OPTIONS = [
    LabelledChoice(value=state, label=USER_STATE_LABELS[state]) for state in ('active', 'disabled')
]


def _not_found() -> Exception:
    return api_error(404, 'not_found', PERSON_NOT_FOUND)


def _view(person: admin.Person) -> AdminUserView:
    row = person.row
    return AdminUserView(
        user_id=str(row.id),
        email=row.email,
        display_name=row.display_name,
        role=row.role,
        role_label=ROLE_LABELS[row.role],
        state=row.state,
        state_label=USER_STATE_LABELS[row.state],
        is_owner=row.is_owner,
        owner_protected=row.is_owner,
        setup_link_allowed=not row.is_owner and row.state in ('pending', 'active'),
        require_passkey=row.require_passkey,
        has_password=row.has_password,
        passkey_count=person.passkeys,
        oidc_linked=row.oidc_linked,
        quota_bytes=row.quota_bytes,
        used_bytes=person.used_bytes,
        library_count=person.library_count,
        photo_count=person.photo_count,
        source_roots=person.source_roots,
        created_at=iso(row.created_at),
        last_sign_in_at=None if row.last_sign_in_at is None else iso(row.last_sign_in_at),
        disabled_at=None if row.disabled_at is None else iso(row.disabled_at),
        delete_after=None if row.delete_after is None else iso(row.delete_after),
        delete_cancellable=person.delete_cancellable,
        blocked_reason=(
            DELETE_BLOCKED.format(libraries=', '.join(person.waiting_on))
            if person.waiting_on
            else None
        ),
    )


def _setup_url(request: Request, link: IssuedLink) -> str:
    """The address a person opens to set up: the server's public address, else the one this request came to."""
    from src.config.accounts import account_settings

    origin = account_settings().public_origin or request.headers.get('origin')
    base = (origin or str(request.base_url)).rstrip('/')
    return f'{base}/setup/{link.token}'


def _when(value: str | None, name: str) -> dt.datetime | None:
    if value is None:
        return None
    try:
        moment = dt.datetime.fromisoformat(value.replace('Z', '+00:00'))
    except ValueError:
        raise api_error(422, 'invalid_request', f'{name} is not an ISO date-time') from None
    if moment.tzinfo is None:
        raise api_error(422, 'invalid_request', f'{name} needs a time zone')
    return moment


@global_router.get('/admin/users', response_model=AdminUserPage, tags=['admin'])
async def list_users(q: Annotated[AdminUsersQuery, Query()]) -> AdminUserPage:
    """People, newest first; a deleted person's tombstone shows only when `state=deleted` is asked for."""
    try:
        page = await admin.list_people(state=q.state, q=q.q, cursor=q.cursor, limit=q.limit)
    except CursorError as exc:
        raise cursor_refused(exc) from exc
    return AdminUserPage(
        users=[_view(p) for p in page.rows],
        role_options=ROLE_OPTIONS,
        state_options=STATE_OPTIONS,
        next_cursor=page.next_cursor,
    )


@global_router.post(
    '/admin/users',
    response_model=AdminUserCreated,
    status_code=201,
    tags=['admin'],
    dependencies=[StepUp],
)
async def create_user(body: AdminUserCreate, request: Request) -> AdminUserCreated:
    """Add a person, waiting to set up. The answer carries their setup link once."""
    person, link = await admin.create_with_link(
        email=body.email,
        display_name=body.display_name,
        role=body.role,
        quota_bytes=body.quota_bytes,
        require_passkey=body.require_passkey,
        context=request_context(request),
    )
    return AdminUserCreated(
        user=_view(person),
        setup_link=_setup_url(request, link),
        setup_expires_at=iso(link.expires_at),
    )


@global_router.get('/admin/users/{user_id}', response_model=AdminUserView, tags=['admin'])
async def get_user(user_id: uuid.UUID) -> AdminUserView:
    try:
        return _view(await admin.get_person(user_id))
    except admin.PersonNotFoundError:
        raise _not_found() from None


@global_router.patch(
    '/admin/users/{user_id}', response_model=AdminUserView, tags=['admin'], dependencies=[StepUp]
)
async def patch_user(user_id: uuid.UUID, body: AdminUserPatch, request: Request) -> AdminUserView:
    """Change role, name, state, quota or `require_passkey`; the owner's role and state are protected."""
    try:
        person = await admin.patch_person(
            user_id, body.model_dump(exclude_unset=True), context=request_context(request)
        )
    except admin.PersonNotFoundError:
        raise _not_found() from None
    return _view(person)


@global_router.post(
    '/admin/users/{user_id}/setup_link',
    response_model=SetupLinkAnswer,
    tags=['admin'],
    dependencies=[StepUp],
)
async def new_setup_link(
    user_id: uuid.UUID,
    request: Request,
    channel: Annotated[Literal['admin', 'email'], Query()] = 'admin',
) -> SetupLinkAnswer:
    """A new setup link; an earlier unused one stops working. Never for the install owner. ``channel=email``
    emails it to the person instead: the answer says it was queued and never holds the link."""
    try:
        link = await admin.issue_link(user_id, context=request_context(request), channel=channel)
    except admin.PersonNotFoundError:
        raise _not_found() from None
    if channel == 'email':
        if not link.queued:
            raise api_error(409, 'share_public_url_missing', EMAIL_NOT_SET_UP)
        return SetupLinkAnswer(
            setup_link=None, setup_expires_at=iso(link.expires_at), queued=True, warning=None
        )
    return SetupLinkAnswer(
        setup_link=_setup_url(request, link), setup_expires_at=iso(link.expires_at)
    )


@global_router.delete(
    '/admin/users/{user_id}', response_model=AdminUserView, tags=['admin'], dependencies=[StepUp]
)
async def delete_user(user_id: uuid.UUID, request: Request) -> AdminUserView:
    """Schedule the deletion: the person's sessions and keys end now and `delete_after` says the day (seven
    days on) their libraries are deleted and the account becomes a tombstone. Never the install owner."""
    try:
        person = await deletion.schedule(user_id, context=request_context(request))
    except admin.PersonNotFoundError:
        raise _not_found() from None
    return _view(person)


@global_router.post(
    '/admin/users/{user_id}/restore',
    response_model=AdminUserView,
    tags=['admin'],
    dependencies=[StepUp],
)
async def restore_user(user_id: uuid.UUID, request: Request) -> AdminUserView:
    """Cancel a scheduled deletion during the grace (409 `delete_grace_over` once the grace is over or a
    library of the person is being deleted)."""
    try:
        person = await deletion.cancel(user_id, context=request_context(request))
    except admin.PersonNotFoundError:
        raise _not_found() from None
    return _view(person)


@global_router.get('/admin/users/{user_id}/sessions', response_model=SessionPage, tags=['admin'])
async def user_sessions(user_id: uuid.UUID, page: PageQ) -> SessionPage:
    """A person's live sessions (none is marked current: this is not their device)."""
    try:
        key = await admin.user_key_of(user_id)
        found = await account.list_sessions(key, cursor=page.cursor, limit=page.limit)
    except admin.PersonNotFoundError:
        raise _not_found() from None
    except CursorError as exc:
        raise cursor_refused(exc) from exc
    return session_page(found, None)


@global_router.post(
    '/admin/users/{user_id}/sessions/revoke',
    status_code=204,
    tags=['admin'],
    dependencies=[StepUp],
)
async def revoke_user_sessions(user_id: uuid.UUID, request: Request) -> Response:
    """End every session of a person. Never the install owner's."""
    try:
        await admin.revoke_person_sessions(user_id, context=request_context(request))
    except admin.PersonNotFoundError:
        raise _not_found() from None
    return Response(status_code=204)


@global_router.get('/admin/audit', response_model=AuditPage, tags=['admin'])
async def audit_log(q: Annotated[AuditQuery, Query()]) -> AuditPage:
    """The audit log, newest first, filtered by kind, person and time."""
    when = (_when(q.from_, 'from'), _when(q.to, 'to'))
    person = None if q.user_id is None else _uuid(q.user_id)
    total: tuple[int, bool] | None = None
    try:
        found = await admin.list_audit(
            kind=q.kind,
            user_id=person,
            at_or_after=when[0],
            before=when[1],
            cursor=q.cursor,
            limit=q.limit,
        )
        if q.cursor is None:
            total = await admin.count_audit(
                kind=q.kind, user_id=person, at_or_after=when[0], before=when[1]
            )
    except admin.PersonNotFoundError:
        raise _not_found() from None
    except CursorError as exc:
        raise cursor_refused(exc) from exc
    view = audit_page(found, name_subject=True)
    if total is None:
        return view
    return view.model_copy(update={'total': total[0], 'total_capped': total[1]})


def _uuid(value: str) -> uuid.UUID:
    parsed = parse_dashed(value)
    if parsed is None:
        raise api_error(422, 'invalid_request', 'user_id is not a person id')
    return parsed
