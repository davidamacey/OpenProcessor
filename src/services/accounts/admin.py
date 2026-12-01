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

from typing import TYPE_CHECKING, Final

from sqlalchemy.exc import IntegrityError

from src.db.repos import accounts
from src.domain.access import ROLES
from src.services.accounts import AccountRefusalError, audit, sessions


if TYPE_CHECKING:
    import datetime as dt

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.account_records import UserRecord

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
