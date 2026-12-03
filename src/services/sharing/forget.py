"""Forget a person who left (chapter 15 INTERFACE section 4): chapter 13's account deletion calls
:func:`forget_user` once, in the transaction that makes the person a tombstone.

What a share holds of the person is cleaned in two places. The database's trigger ``users_share_forget`` (the
same transaction, fired by the state becoming ``deleted``) deletes their groups, memberships, grants, exits,
partner shares, outbox and preference rows and clears the author of their comments; this clears every other
column that names them, so a photo they added to a shared album and a share they made are served as made by
"a person who left". Idempotent: a second call finds nothing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.db.repos import share_forget


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession


async def forget_user(session: AsyncSession, user_key: int) -> int:
    """Clear the person from what the trigger leaves; how many rows changed. Runs in the caller's deployment
    transaction under the system actor, and never commits."""
    return await share_forget.clear_person(session, user_key)
