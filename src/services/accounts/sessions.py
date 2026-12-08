"""Cookie sessions: a new token at every sign-in, a hash in the database, and the rules of when one ends.

The token is 32 random bytes (``secrets.token_urlsafe(32)``, OWASP Session Management Cheat Sheet: at
least 64 bits of entropy from a CSPRNG); the cookie holds it and ``user_sessions.token_sha256`` its
SHA-256, so a copy of the database holds no usable session. A session ends at the first of: a revoke,
``idle_expires_at`` (14 days after the last use, moved forward at most every 5 minutes), the absolute
``expires_at`` (90 days from the sign-in) and the person leaving state ``active``. A step-up (password
confirmation), a change of role and a sign-in made with a session cookie issue a new token and revoke
the old session in the same transaction.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import secrets
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.db.repos import accounts
from src.domain.access import LAST_SEEN_WRITE_EVERY, SESSION_ABSOLUTE, SESSION_IDLE, STEP_UP_WINDOW
from src.services.accounts import AccountRefusalError


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.account_records import SessionRecord


@dataclass(frozen=True, slots=True)
class IssuedSession:
    """A session just made: the token goes to the cookie once, the rest to the answer."""

    token: str
    session_key: int
    session_id: uuid.UUID
    expires_at: dt.datetime
    idle_expires_at: dt.datetime
    reauth_at: dt.datetime | None
    elevated_until: dt.datetime | None


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def new_token() -> str:
    return secrets.token_urlsafe(32)


def token_digest(token: str) -> bytes:
    return hashlib.sha256(token.encode()).digest()


def idle_deadline(now: dt.datetime, expires_at: dt.datetime) -> dt.datetime:
    """The idle expiry from ``now``, never past the absolute one."""
    return min(now + SESSION_IDLE, expires_at)


def refuse_if_ended(record: SessionRecord, now: dt.datetime) -> None:
    """401 ``session_expired`` (and the cookie cleared) when the session or its person no longer counts."""
    if (
        record.revoked_at is not None
        or now >= record.idle_expires_at
        or now >= record.expires_at
        or record.state != 'active'
    ):
        raise AccountRefusalError(401, 'session_expired', clear_cookie=True)


def last_seen_due(record: SessionRecord, now: dt.datetime) -> bool:
    return now - record.last_seen_at >= LAST_SEEN_WRITE_EVERY


def reauth_fresh(record: SessionRecord, now: dt.datetime) -> bool:
    """Step-up counts for ``STEP_UP_WINDOW`` after the last confirmation."""
    return record.reauth_at is not None and now - record.reauth_at < STEP_UP_WINDOW


def elevated(record: SessionRecord, now: dt.datetime) -> bool:
    return record.elevated_until is not None and now < record.elevated_until


async def issue(
    session: AsyncSession,
    *,
    user_key: int,
    auth_method: str,
    now: dt.datetime,
    ip: str | None,
    user_agent: str,
    replaces: SessionRecord | None = None,
) -> IssuedSession:
    """A new session for a person who just proved who they are (the sign-in is itself a confirmation).
    ``replaces`` is the session the request presented: it is revoked in the same transaction, so a
    sign-in renews the session and the old token is refused on every replica (OWASP Session Management
    Cheat Sheet, "Renew the Session ID after any privilege level change"; ASVS 7.2.4)."""
    token = new_token()
    expires_at = now + SESSION_ABSOLUTE
    idle = idle_deadline(now, expires_at)
    session_key, session_id = await accounts.insert_session(
        session,
        user_key=user_key,
        token_sha256=token_digest(token),
        auth_method=auth_method,
        now=now,
        idle_expires_at=idle,
        expires_at=expires_at,
        ip=ip,
        user_agent=user_agent,
    )
    if replaces is not None:
        await accounts.revoke_session(session, replaces.session_key, 'revoked', now)
    return IssuedSession(token, session_key, session_id, expires_at, idle, now, None)


async def rotate(
    session: AsyncSession,
    old: SessionRecord,
    *,
    now: dt.datetime,
    ip: str | None,
    user_agent: str,
    confirmed: bool,
) -> IssuedSession:
    """Replace a session by one with a new token, in the caller's transaction: the old one is revoked
    and the new one keeps its absolute expiry, its method and its elevation. ``confirmed`` marks the
    new session as just confirmed (a step-up); a role change passes ``False`` and keeps the old time."""
    token = new_token()
    reauth_at = now if confirmed else old.reauth_at
    session_key, session_id = await accounts.insert_session(
        session,
        user_key=old.user_key,
        token_sha256=token_digest(token),
        auth_method=old.auth_method,
        now=now,
        idle_expires_at=idle_deadline(now, old.expires_at),
        expires_at=old.expires_at,
        ip=ip,
        user_agent=user_agent,
        reauth_at=reauth_at,
        elevated_at=old.elevated_at,
        elevated_until=old.elevated_until,
    )
    await accounts.revoke_session(session, old.session_key, 'revoked', now)
    return IssuedSession(
        token,
        session_key,
        session_id,
        old.expires_at,
        idle_deadline(now, old.expires_at),
        reauth_at,
        old.elevated_until,
    )


async def revoke(session: AsyncSession, session_key: int, reason: str, now: dt.datetime) -> bool:
    """End one session; whether it was still live."""
    return await accounts.revoke_session(session, session_key, reason, now)
