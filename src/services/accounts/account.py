"""A signed-in person's own account: profile, password, sessions and security activity (chapter 13).

Every read and write runs in a ``credential_tx`` with the person's key in its predicate (the account
tables' row security hides other people's rows from a person's own transaction, so these services read
as the system and name the person themselves). A person never reaches another person's row: the key
comes from the principal, never from the request.

Paging: lists are keyset pages over the index of their statement; the cursor is the shared opaque cursor
of ``src.services.curation.list_cursor`` carrying the last row's (time, key).
"""

from __future__ import annotations

import datetime as dt
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy.exc import IntegrityError

from src.db.repos import accounts, audit_events
from src.services.accounts import AccountRefusalError, audit, passwords, rate_limits, sessions
from src.services.accounts.credentials import credential_tx
from src.services.curation.list_cursor import CursorError, decode_cursor, encode_cursor


if TYPE_CHECKING:
    from collections.abc import Callable

    from src.domain.account_records import AuditRow, SessionRecord, SessionRow, UserRecord

SESSIONS_SORT = 'account_sessions'
ACTIVITY_SORT = 'account_activity'


@dataclass(frozen=True, slots=True)
class Snapshot:
    """The person as ``GET /account`` shows them."""

    user: UserRecord
    passkeys: int
    oidc_linked: bool


@dataclass(frozen=True, slots=True)
class Page[Row]:
    """One keyset page: the rows and the cursor of the next page, or ``None`` at the end."""

    rows: list[Row]
    next_cursor: str | None


def after_of(cursor: str | None, sort_id: str) -> tuple[dt.datetime, int] | None:
    """The (time, key) a cursor resumes after; :class:`CursorError` for a cursor of another list."""
    if cursor is None:
        return None
    stamp, key = decode_cursor(cursor, sort_id=sort_id)
    if not isinstance(stamp, str) or isinstance(key, bool) or not isinstance(key, int):
        msg = 'cursor value is not one this route served'
        raise CursorError(msg)
    try:
        return dt.datetime.fromisoformat(stamp), key
    except ValueError as exc:
        msg = 'cursor value is not one this route served'
        raise CursorError(msg) from exc


def cursor_after(sort_id: str, at: dt.datetime, key: int) -> str:
    return encode_cursor(sort_id, [at.isoformat(timespec='microseconds'), key])


def cut[Row](
    rows: list[Row], limit: int, sort_id: str, mark: Callable[[Row], tuple[dt.datetime, int]]
) -> Page[Row]:
    """``rows`` was read with one row past ``limit``: drop it and, when it was there, mint the cursor after
    the last row kept. ``mark`` gives a row's (time, key)."""
    if len(rows) <= limit:
        return Page(rows, None)
    return Page(rows[:limit], cursor_after(sort_id, *mark(rows[limit - 1])))


async def snapshot(user_key: int) -> Snapshot:
    """The person's row, how many passkeys they hold and whether a provider account is linked."""
    async with credential_tx('own account') as session:
        user = await accounts.user_by_key(session, user_key)
        if user is None:
            raise AccountRefusalError(401, 'session_expired', clear_cookie=True)
        return Snapshot(
            user,
            await accounts.count_passkeys(session, user_key),
            await accounts.oidc_linked(session, user_key),
        )


async def update_profile(
    record: SessionRecord,
    *,
    display_name: str | None,
    email: str | None,
    context: audit.AuditContext,
) -> bool:
    """Change the name and, for a password account, the email; answers whether the email changed.

    An email another person already uses is 409 ``email_taken``, the answer the admin create gives (one
    code for both; a 200 with the email unchanged would say a change happened when it did not). Nothing is
    changed then, and the refusal is audited (``refused``) before the answer is raised. An email on a
    provider-linked account is left as it was and the audit row says ``refused``: the screen does not
    offer the field (``email_editable``)."""
    taken = False
    async with credential_tx('own profile') as session:
        user = await accounts.user_by_key(session, record.user_key)
        if user is None:
            raise AccountRefusalError(401, 'session_expired', clear_cookie=True)
        name = None if display_name is None or display_name == user.display_name else display_name
        wanted = None if email is None or email == user.email else email
        refused = wanted is not None and await accounts.oidc_linked(session, user.user_key)
        wanted = None if refused else wanted
        email_changed = False
        if name is not None or wanted is not None:
            try:
                async with session.begin_nested():
                    await accounts.set_profile(session, user.user_key, name, wanted)
                email_changed = wanted is not None
            except IntegrityError:
                refused = taken = True
                name = None
        acted = _acted(context, record)
        changed = [
            field
            for field, did in (('display_name', name is not None), ('email', email_changed))
            if did
        ]
        if changed:
            await audit.record_in(
                session,
                'user_changed',
                'ok',
                acted,
                subject_user_key=user.user_key,
                detail={'fields': changed},
            )
        if refused:
            await audit.record_in(
                session,
                'user_changed',
                'refused',
                acted,
                subject_user_key=user.user_key,
                detail={'fields': ['email']},
            )
    if taken:
        raise AccountRefusalError(409, 'email_taken')
    return email_changed


async def change_password(
    record: SessionRecord, current: str, new: str, context: audit.AuditContext, min_length: int
) -> int:
    """Set a new password: the current one is checked first, every other session ends (reason
    ``password_changed``) and the locked folder closes on this one. Answers how many sessions ended."""
    key = str(record.user_key)
    await rate_limits.ensure_room('step_up_person', key, context=context)
    async with credential_tx('password change lookup') as session:
        user = await accounts.user_by_key(session, record.user_key)
    stored = user.password_hash if user is not None and user.state == 'active' else None
    ok, _rehash = await passwords.verify_password(stored, current)
    if not ok or user is None:
        await rate_limits.record_failure('step_up_person', key)
        await audit.record(
            'password_changed',
            'refused',
            _acted(context, record),
            subject_user_key=record.user_key,
            detail={'reason': 'current_password_wrong'},
        )
        raise AccountRefusalError(401, 'login_failed')
    hashed = await passwords.hash_password(passwords.check_policy(new, min_length))
    now = sessions.utc_now()
    async with credential_tx('password change') as session:
        await accounts.set_password(session, record.user_key, hashed, now)
        ended = await accounts.revoke_user_sessions(
            session, record.user_key, 'password_changed', now, except_session_key=record.session_key
        )
        await accounts.end_elevation(session, record.session_key)
        await audit.record_in(
            session,
            'password_changed',
            'ok',
            _acted(context, record),
            subject_user_key=record.user_key,
            detail={'sessions_revoked': ended},
        )
    await rate_limits.clear('step_up_person', key)
    return ended


async def list_sessions(user_key: int, *, cursor: str | None, limit: int) -> Page[SessionRow]:
    """A person's live sessions, most recently seen first (A5)."""
    after = after_of(cursor, SESSIONS_SORT)
    async with credential_tx('own sessions') as session:
        rows = await accounts.sessions_page(
            session, user_key, now=sessions.utc_now(), after=after, limit=limit
        )
    return cut(rows, limit, SESSIONS_SORT, lambda r: (r.last_seen_at, r.session_key))


async def revoke_one(
    record: SessionRecord, public_id: uuid.UUID, context: audit.AuditContext
) -> bool:
    """End one of the person's own sessions (reason ``revoked``; ``sign_out`` when it is this one);
    answers whether it was theirs and live."""
    now = sessions.utc_now()
    async with credential_tx('revoke own session') as session:
        key = await accounts.live_session_key(session, record.user_key, public_id)
        if key is None:
            return False
        this = key == record.session_key
        await sessions.revoke(session, key, 'sign_out' if this else 'revoked', now)
        await audit.record_in(
            session,
            'sign_out' if this else 'session_revoked',
            'ok',
            _acted(context, record),
            subject_user_key=record.user_key,
            detail={'session_id': str(public_id)},
        )
        return True


async def revoke_others(record: SessionRecord, context: audit.AuditContext) -> int:
    """End every session of the person but this one; answers how many ended."""
    now = sessions.utc_now()
    async with credential_tx('revoke other sessions') as session:
        ended = await accounts.revoke_user_sessions(
            session, record.user_key, 'revoked', now, except_session_key=record.session_key
        )
        await audit.record_in(
            session,
            'session_revoked',
            'ok',
            _acted(context, record),
            subject_user_key=record.user_key,
            detail={'count': ended},
        )
        return ended


async def activity(user_key: int, *, cursor: str | None, limit: int) -> Page[AuditRow]:
    """The security events about a person, newest first (A12 on ``ix_audit_events_subject``)."""
    after = after_of(cursor, ACTIVITY_SORT)
    async with credential_tx('own activity') as session:
        rows = await audit_events.page(session, subject_user_key=user_key, after=after, limit=limit)
    return cut(rows, limit, ACTIVITY_SORT, lambda r: (r.at, r.event_key))


def _acted(context: audit.AuditContext, record: SessionRecord) -> audit.AuditContext:
    return audit.AuditContext(
        ip=context.ip,
        user_agent=context.user_agent,
        actor_user_key=record.user_key,
        session_id=record.id,
    )
