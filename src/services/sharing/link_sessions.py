"""A link visitor's session: a token in the cookie, its SHA-256 in the database (chapter 15 INTERFACE section 5).

The token is ``secrets.token_urlsafe(32)`` (OWASP Session Management Cheat Sheet: at least 64 bits of entropy
from a CSPRNG, https://cheatsheetseries.owasp.org/cheatsheets/Session_Management_Cheat_Sheet.html) and is
hashed as chapter 13's sessions are (``sessions.token_digest``, one hasher). A session lives until the earlier
of its link's expiry and ``SESSION_DAYS``; a link keeps at most ``SESSION_MAX_PER_LINK`` of them, the oldest
deleted. A session is ``gate`` while a password is still to be accepted and ``open`` after; a revoke, a
password change and a rotated key end them all. The database refuses a session that is not ``open`` or past
its expiry (``op_bind_scope``), so a check here is only the first, early answer.
"""

from __future__ import annotations

import datetime as dt
import secrets
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.domain.share_words import SESSION_DAYS, SESSION_MAX_PER_LINK
from src.services.accounts import sessions
from src.services.sharing import credentials


if TYPE_CHECKING:
    from src.db.repos.share_directory import LinkRecord, LinkSessionRecord


@dataclass(frozen=True, slots=True)
class IssuedLinkSession:
    """A session just made: the token goes to the cookie once."""

    token: str
    session_key: int
    expires_at: dt.datetime


def session_expiry(link_expires_at: dt.datetime, now: dt.datetime) -> dt.datetime:
    """The earlier of the link's expiry and ``SESSION_DAYS`` from ``now``."""
    return min(link_expires_at, now + dt.timedelta(days=SESSION_DAYS))


async def issue(link: LinkRecord, *, needs_password: bool) -> IssuedLinkSession | None:
    """A new session of ``link``: ``gate`` when a password is to be asked, else ``open``; ``None`` when the
    link was revoked meanwhile."""
    token = secrets.token_urlsafe(32)
    expires_at = session_expiry(link.expires_at, sessions.utc_now())
    key = await credentials.issue_session(
        link,
        token_hash=sessions.token_digest(token),
        state='gate' if needs_password else 'open',
        expires_at=expires_at,
        keep=SESSION_MAX_PER_LINK,
    )
    return None if key is None else IssuedLinkSession(token, key, expires_at)


async def read(token: str) -> LinkSessionRecord | None:
    """The session a cookie's token names, with its link, or ``None``. It judges nothing: a revoked link, an
    expired session and a ``gate`` session are the guard's to refuse (``src.services.sharing.guard``)."""
    return await credentials.link_session(token)


async def end_all(link_key: int) -> int:
    """End every session of a link."""
    return await credentials.end_sessions(link_key)
