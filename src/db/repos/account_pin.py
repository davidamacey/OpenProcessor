"""The statements of the locked folder's PIN and of a session's elevation (chapter 13, INTERFACE section 10).

Every function takes a session already inside a transaction and never commits; the services run them as the
person (``credentials.person_tx``), so the account tables' row security shows the person's own rows only.
Each statement reads a primary key (``users``, ``user_sessions``) or the person's live sessions
(``ix_user_sessions_user_seen``). The extension of an elevation is a compare-and-swap on the end it read, so
two requests that both extend write one value and neither can lengthen a session past its ceiling.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy import update

from src.db.models.accounts import User, UserSession


if TYPE_CHECKING:
    import datetime as dt

    from sqlalchemy.ext.asyncio import AsyncSession


def _changed(result: Any) -> int:
    return int(result.rowcount)


async def set_pin_hash(
    session: AsyncSession, user_key: int, pin_hash: str, now: dt.datetime
) -> None:
    """Store the Argon2id hash of a new PIN (a set, a reset, or a rehash after an unlock)."""
    await session.execute(
        update(User).where(User.user_key == user_key).values(pin_hash=pin_hash, updated_at=now)
    )


async def open_elevation(
    session: AsyncSession, session_key: int, at: dt.datetime, until: dt.datetime
) -> None:
    """Open the folder on a session: ``elevated_at`` and ``elevated_until``."""
    await session.execute(
        update(UserSession)
        .where(UserSession.session_key == session_key, UserSession.revoked_at.is_(None))
        .values(elevated_at=at, elevated_until=until)
    )


async def extend_elevation(
    session: AsyncSession, session_key: int, *, read_until: dt.datetime, until: dt.datetime
) -> bool:
    """Move the end to ``until`` when it is still ``read_until``; whether this call moved it."""
    result = await session.execute(
        update(UserSession)
        .where(
            UserSession.session_key == session_key,
            UserSession.elevated_until == read_until,
            UserSession.revoked_at.is_(None),
        )
        .values(elevated_until=until)
    )
    return _changed(result) == 1


async def end_user_elevation(session: AsyncSession, user_key: int) -> int:
    """Shut the folder on every live session of a person (a PIN change); how many were open."""
    result = await session.execute(
        update(UserSession)
        .where(
            UserSession.user_key == user_key,
            UserSession.revoked_at.is_(None),
            UserSession.elevated_until.is_not(None),
        )
        .values(elevated_at=None, elevated_until=None)
    )
    return _changed(result)
