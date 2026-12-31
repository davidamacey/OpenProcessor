"""An administrator's acts on a person: make one, change their role, quota and state (chapter 13 section 8).

Every function runs in the caller's transaction (``credentials.credential_tx`` opens it as the system
actor: this module is on ``SYSTEM_ACTOR_MODULES`` and the admin route class is the permission) and writes
its audit row there, so an act and its row commit together. ``create_person``, ``set_role`` and
``set_quota`` are also called by single sign-on (L-OIDC) and by the quota lane.

The install owner is protected: no function here changes the owner's role or state (409
``owner_protected``); a quota is the one thing an administrator may set on the owner. A person being
deleted (or deleted) cannot be changed: deletion is ``deletion.py``'s, and its cancel is the only way back.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy.exc import IntegrityError

from src.db.repos import account_usage, accounts, audit_events, project_counts
from src.domain.access import ROLES
from src.services.accounts import AccountRefusalError, audit, sessions, setup_links
from src.services.accounts.account import Page, after_of, cut
from src.services.accounts.credentials import credential_tx


if TYPE_CHECKING:
    import datetime as dt
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.account_records import AuditRow, PersonRow, UserRecord

CREATE_STATES: Final = ('pending', 'active')
"""A person is made waiting for their setup link, or already active (a provider account that signed in)."""
SETTABLE_STATES: Final = ('active', 'disabled')
"""What an administrator can set; ``deleting`` and ``deleted`` belong to the delete flow."""


class PersonNotFoundError(LookupError):
    """No person has that key."""


async def _load(session: AsyncSession, user_key: int) -> UserRecord:
    user = await accounts.user_by_key(session, user_key)
    if user is None:
        raise PersonNotFoundError(user_key)
    return user


def _refuse_if_gone(user: UserRecord) -> None:
    if user.state in ('deleting', 'deleted'):
        raise AccountRefusalError(409, 'user_not_active')


def _refuse_if_owner(user: UserRecord) -> None:
    if user.is_owner:
        raise AccountRefusalError(409, 'owner_protected')


def _check_quota(quota_bytes: int | None) -> None:
    if quota_bytes is not None and (isinstance(quota_bytes, bool) or quota_bytes < 0):
        msg = f'not a quota: {quota_bytes!r}'
        raise ValueError(msg)


async def create_person(
    session: AsyncSession,
    *,
    email: str,
    display_name: str,
    role: str = 'user',
    state: str = 'pending',
    created_by_user_key: int | None = None,
    quota_bytes: int | None = None,
    require_passkey: bool = False,
    oidc_issuer: str | None = None,
    oidc_subject: str | None = None,
    context: audit.AuditContext,
    now: dt.datetime | None = None,
) -> UserRecord:
    """Add a person (``user_created``); an email taken in any case is 409 ``email_taken``.

    ``created_by_user_key`` is the administrator, or ``None`` for a provider account the server made at
    its first sign-in (then ``oidc_issuer`` and ``oidc_subject`` link it in the same insert)."""
    if role not in ROLES:
        msg = f'not a role: {role!r}'
        raise ValueError(msg)
    if state not in CREATE_STATES:
        msg = f'not a state a person is made in: {state!r}'
        raise ValueError(msg)
    _check_quota(quota_bytes)
    now = now or sessions.utc_now()
    try:
        created = await accounts.insert_user(
            session,
            email=email.strip(),
            display_name=display_name,
            role=role,
            state=state,
            quota_bytes=quota_bytes,
            require_passkey=require_passkey,
            oidc_issuer=oidc_issuer,
            oidc_subject=oidc_subject,
            created_by_user_key=created_by_user_key,
            now=now,
        )
    except IntegrityError:
        raise AccountRefusalError(409, 'email_taken') from None
    await audit.record_in(
        session,
        'user_created',
        'ok',
        context,
        subject_user_key=created.user_key,
        detail={'role': role, 'state': state},
    )
    return created


async def set_role(
    session: AsyncSession,
    user_key: int,
    role: str,
    *,
    context: audit.AuditContext,
    now: dt.datetime | None = None,
) -> UserRecord:
    """Change a person's role (``user_changed``, field ``role``); the same role writes nothing."""
    if role not in ROLES:
        msg = f'not a role: {role!r}'
        raise ValueError(msg)
    user = await _load(session, user_key)
    _refuse_if_gone(user)
    if user.role == role:
        return user
    _refuse_if_owner(user)
    now = now or sessions.utc_now()
    await accounts.set_role(session, user_key, role, now)
    await audit.record_in(
        session,
        'user_changed',
        'ok',
        context,
        subject_user_key=user_key,
        detail={'field': 'role', 'from': user.role, 'to': role},
    )
    return await _load(session, user_key)


async def set_quota(
    session: AsyncSession,
    user_key: int,
    quota_bytes: int | None,
    *,
    context: audit.AuditContext,
    now: dt.datetime | None = None,
) -> UserRecord:
    """Set a person's storage limit in bytes, or remove it with ``None`` (``user_changed``, field
    ``quota_bytes``). The owner may have one."""
    _check_quota(quota_bytes)
    user = await _load(session, user_key)
    _refuse_if_gone(user)
    now = now or sessions.utc_now()
    await accounts.set_quota(session, user_key, quota_bytes, now)
    await audit.record_in(
        session,
        'user_changed',
        'ok',
        context,
        subject_user_key=user_key,
        detail={'field': 'quota_bytes', 'to': quota_bytes},
    )
    return user


async def set_state(
    session: AsyncSession,
    user_key: int,
    state: str,
    *,
    context: audit.AuditContext,
    now: dt.datetime | None = None,
) -> UserRecord:
    """Disable a person (their sessions and keys end, reason ``user_disabled``; ``user_disabled``) or enable
    them again (``user_enabled``): back to ``active``, or to ``pending`` when they never set up a way to
    sign in. The same state writes nothing; ``pending`` cannot be made ``active`` by hand."""
    if state not in SETTABLE_STATES:
        msg = f'not a state an administrator sets: {state!r}'
        raise ValueError(msg)
    user = await _load(session, user_key)
    _refuse_if_gone(user)
    _refuse_if_owner(user)
    now = now or sessions.utc_now()
    if state == 'disabled':
        if user.state == 'disabled':
            return user
        await accounts.set_user_state(session, user_key, 'disabled', now, now)
        ended = await accounts.revoke_user_sessions(session, user_key, 'user_disabled', now)
        keys = await accounts.revoke_user_keys(session, user_key, now)
        await audit.record_in(
            session,
            'user_disabled',
            'ok',
            context,
            subject_user_key=user_key,
            detail={'sessions_revoked': ended, 'keys_revoked': keys},
        )
    else:
        if user.state == 'active':
            return user
        if user.state == 'pending':
            raise AccountRefusalError(409, 'user_not_active')
        restored = 'active' if await accounts.has_sign_in_method(session, user_key) else 'pending'
        await accounts.set_user_state(session, user_key, restored, now, None)
        await audit.record_in(
            session,
            'user_enabled',
            'ok',
            context,
            subject_user_key=user_key,
            detail={'state': restored},
        )
    return await _load(session, user_key)


async def set_display_name(
    session: AsyncSession,
    user_key: int,
    display_name: str,
    *,
    context: audit.AuditContext,
    now: dt.datetime | None = None,
) -> UserRecord:
    """Change a person's name (``user_changed``, field ``display_name``); the owner's may be changed."""
    user = await _load(session, user_key)
    _refuse_if_gone(user)
    if user.display_name == display_name:
        return user
    await accounts.set_display_name(session, user_key, display_name, now or sessions.utc_now())
    await audit.record_in(
        session,
        'user_changed',
        'ok',
        context,
        subject_user_key=user_key,
        detail={'field': 'display_name'},
    )
    return await _load(session, user_key)


async def set_require_passkey(
    session: AsyncSession,
    user_key: int,
    required: bool,
    *,
    context: audit.AuditContext,
    now: dt.datetime | None = None,
) -> UserRecord:
    """Require a person to sign in with a passkey (``user_changed``, field ``require_passkey``). Turning it
    on for a person with no passkey is 409 ``passkey_required``: they would have no way in."""
    user = await _load(session, user_key)
    _refuse_if_gone(user)
    _refuse_if_owner(user)
    if user.require_passkey == required:
        return user
    if required and await accounts.count_passkeys(session, user_key) == 0:
        raise AccountRefusalError(409, 'passkey_required')
    await accounts.set_require_passkey(session, user_key, required, now or sessions.utc_now())
    await audit.record_in(
        session,
        'user_changed',
        'ok',
        context,
        subject_user_key=user_key,
        detail={'field': 'require_passkey', 'to': required},
    )
    return await _load(session, user_key)


# --- the administrator's routes ------------------------------------------------------------

USERS_SORT = 'admin_users'
AUDIT_SORT = 'admin_audit'
PATCH_FIELDS: Final = ('display_name', 'role', 'quota_bytes', 'require_passkey', 'state')
"""The fields of ``AdminUserPatch``, in the order they are applied: a refusal of a later one undoes the earlier."""


@dataclass(frozen=True, slots=True)
class Person:
    """A person with what the administrator's screen shows beside them."""

    row: PersonRow
    passkeys: int
    used_bytes: int
    library_count: int
    photo_count: int
    source_roots: list[str]
    waiting_on: list[str] = field(default_factory=list)
    """Libraries a person whose grace has ended still has: the delete is waiting on them."""
    delete_cancellable: bool = False
    """Being deleted, and the grace is not over."""


async def _people(session: AsyncSession, rows: list[PersonRow]) -> list[Person]:
    """The extras of a page of people, one statement per kind for the whole page."""
    keys = [row.user_key for row in rows]
    if not keys:
        return []
    passkeys = await accounts.passkey_counts(session, keys)
    roots = await account_usage.source_roots_of(session, keys)
    owned = await account_usage.owned_projects(session, keys)
    projects = [p for ids in owned.values() for p in ids]
    sizes = await account_usage.uploaded_bytes(session, projects) if projects else {}
    totals = await project_counts.project_totals(session, projects)
    now = sessions.utc_now()
    due = [
        row.user_key
        for row in rows
        if row.state == 'deleting' and row.delete_after is not None and row.delete_after <= now
    ]
    waiting = await account_usage.waiting_library_names(session, due) if due else {}
    return [
        Person(
            row,
            passkeys.get(row.user_key, 0),
            sum(sizes.get(p, 0) for p in owned.get(row.user_key, [])),
            len(owned.get(row.user_key, [])),
            sum(totals[p].images for p in owned.get(row.user_key, [])),
            roots.get(row.user_key, []),
            waiting.get(row.user_key, []),
            row.state == 'deleting' and row.user_key not in due,
        )
        for row in rows
    ]


async def person_in(session: AsyncSession, public_id: uuid.UUID) -> Person:
    """A person with what the administrator's screen shows, in the caller's transaction."""
    row = await accounts.person_by_id(session, public_id)
    if row is None:
        raise PersonNotFoundError(public_id)
    return (await _people(session, [row]))[0]


async def list_people(
    *, state: str | None, q: str | None, cursor: str | None, limit: int
) -> Page[Person]:
    """People, newest first (A10)."""
    after = after_of(cursor, USERS_SORT)
    async with credential_tx('admin people') as session:
        rows = await accounts.people_page(session, state=state, q=q, after=after, limit=limit)
        page = cut(rows, limit, USERS_SORT, lambda r: (r.created_at, r.user_key))
        return Page(await _people(session, page.rows), page.next_cursor)


async def get_person(public_id: uuid.UUID) -> Person:
    async with credential_tx('admin person') as session:
        return await person_in(session, public_id)


async def create_with_link(
    *,
    email: str,
    display_name: str,
    role: str,
    quota_bytes: int | None,
    require_passkey: bool,
    context: audit.AuditContext,
) -> tuple[Person, setup_links.IssuedLink]:
    """Add a person and make their first setup link in one transaction: the link is answered once."""
    now = sessions.utc_now()
    async with credential_tx('admin create person') as session:
        created = await create_person(
            session,
            email=email,
            display_name=display_name,
            role=role,
            created_by_user_key=context.actor_user_key,
            quota_bytes=quota_bytes,
            require_passkey=require_passkey,
            context=context,
            now=now,
        )
        link = await setup_links.issue(session, user_key=created.user_key, context=context, now=now)
        return await person_in(session, created.id), link


async def patch_person(
    public_id: uuid.UUID, changes: dict[str, Any], *, context: audit.AuditContext
) -> Person:
    """Apply an ``AdminUserPatch`` (``changes`` holds only the fields the request named) in one
    transaction: the first refusal undoes the rest."""
    now = sessions.utc_now()
    async with credential_tx('admin change person') as session:
        row = await accounts.person_by_id(session, public_id)
        if row is None:
            raise PersonNotFoundError(public_id)
        key = row.user_key
        for field in PATCH_FIELDS:
            if field not in changes:
                continue
            value = changes[field]
            if field == 'display_name':
                await set_display_name(session, key, value, context=context, now=now)
            elif field == 'role':
                await set_role(session, key, value, context=context, now=now)
            elif field == 'quota_bytes':
                await set_quota(session, key, value, context=context, now=now)
            elif field == 'require_passkey':
                await set_require_passkey(session, key, value, context=context, now=now)
            else:
                await set_state(session, key, value, context=context, now=now)
        return await person_in(session, public_id)


async def issue_link(
    public_id: uuid.UUID,
    *,
    context: audit.AuditContext,
    channel: setup_links.Channel = 'admin',
) -> setup_links.IssuedLink:
    """A new setup link for a person (an earlier unused one stops working). The install owner's comes from
    the server's terminal only (409 ``owner_protected``, to every administrator); a disabled or deleting
    person has none (403 ``user_not_active``)."""
    async with credential_tx('admin setup link') as session:
        user = await load_by_public_id(session, public_id)
        _refuse_if_owner(user)
        if user.state not in setup_links.SETUP_STATES:
            raise AccountRefusalError(403, 'user_not_active')
        return await setup_links.issue(
            session,
            user_key=user.user_key,
            context=context,
            now=sessions.utc_now(),
            channel=channel,
            reset=user.state == 'active',
        )


async def revoke_person_sessions(public_id: uuid.UUID, *, context: audit.AuditContext) -> int:
    """End every session of a person (reason ``revoked``); the owner's cannot be ended from here."""
    now = sessions.utc_now()
    async with credential_tx('admin revoke sessions') as session:
        user = await load_by_public_id(session, public_id)
        _refuse_if_owner(user)
        ended = await accounts.revoke_user_sessions(session, user.user_key, 'revoked', now)
        await audit.record_in(
            session,
            'session_revoked',
            'ok',
            context,
            subject_user_key=user.user_key,
            detail={'count': ended},
        )
        return ended


async def user_key_of(public_id: uuid.UUID) -> int:
    """The inner key of a person by public id, for the lists that are keyed on it."""
    async with credential_tx('admin person key') as session:
        key = await accounts.user_key_of(session, public_id)
    if key is None:
        raise PersonNotFoundError(public_id)
    return key


async def list_audit(
    *,
    kind: str | None,
    user_id: uuid.UUID | None,
    at_or_after: dt.datetime | None,
    before: dt.datetime | None,
    cursor: str | None,
    limit: int,
) -> Page[AuditRow]:
    """The audit log, newest first (A12); ``user_id`` keeps the rows about that person."""
    after = after_of(cursor, AUDIT_SORT)
    async with credential_tx('admin audit') as session:
        subject = None if user_id is None else (await load_by_public_id(session, user_id)).user_key
        rows = await audit_events.page(
            session,
            subject_user_key=subject,
            kind=kind,
            at_or_after=at_or_after,
            before=before,
            after=after,
            limit=limit,
        )
    if not rows:
        return Page([], None)
    return cut(rows, limit, AUDIT_SORT, lambda r: (r.at, r.event_key))


AUDIT_COUNT_CAP = 10_000
"""The log is counted up to this many rows; a log with more is shown as "10,000+"."""


async def count_audit(
    *,
    kind: str | None,
    user_id: uuid.UUID | None,
    at_or_after: dt.datetime | None,
    before: dt.datetime | None,
) -> tuple[int, bool]:
    """How many rows of the log the filters match, capped at :data:`AUDIT_COUNT_CAP`, and whether it was capped."""
    async with credential_tx('admin audit') as session:
        subject = None if user_id is None else (await load_by_public_id(session, user_id)).user_key
        counted = await audit_events.count_capped(
            session,
            subject_user_key=subject,
            kind=kind,
            at_or_after=at_or_after,
            before=before,
            cap=AUDIT_COUNT_CAP,
        )
    return counted, counted >= AUDIT_COUNT_CAP


async def load_by_public_id(session: AsyncSession, public_id: uuid.UUID) -> UserRecord:
    """A person by public id, or :class:`PersonNotFoundError`."""
    row = await accounts.person_by_id(session, public_id)
    if row is None:
        raise PersonNotFoundError(public_id)
    return await _load(session, row.user_key)
