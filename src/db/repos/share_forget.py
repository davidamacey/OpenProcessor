"""What names a person in a share after the database's own cleanup (chapter 15 INTERFACE section 4).

A person is never deleted (chapter 13: the row becomes a tombstone), so no ``ON DELETE SET NULL`` fires. The
trigger ``users_share_forget`` of ``0038_sharing`` already deletes the person's groups, memberships, grants,
exits, partner shares, outbox and preference rows and clears the author of their comments. These statements
clear the rest: who added a photo to a shared album and who made a share, a grant or a link.

Every function takes the caller's session inside the caller's own transaction (a deployment-wide one under
the system actor: the rows are in every library) and never commits. Each column
has a partial index (``IS NOT NULL``, revision 0038), so each statement reads only the rows that name a person.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy import update

from src.db.models.sharing import AlbumShare, ShareContribution, ShareGrant, ShareLink
from src.db.rowcount import rows_affected


if TYPE_CHECKING:
    from sqlalchemy import Update
    from sqlalchemy.ext.asyncio import AsyncSession

_COLUMNS: tuple[Any, ...] = (
    ShareContribution.contributor_user_key,
    AlbumShare.created_by_user_key,
    ShareGrant.created_by_user_key,
    ShareLink.created_by_user_key,
)


def clear_person_stmts(user_key: int) -> list[Update]:
    """One ``UPDATE`` per column that names the person."""
    return [
        update(column.class_).where(column == user_key).values({column.key: None})
        for column in _COLUMNS
    ]


async def clear_person(session: AsyncSession, user_key: int) -> int:
    """Set the person's key to null in every column that names them; how many rows changed."""
    changed = 0
    for stmt in clear_person_stmts(user_key):
        result = await session.execute(stmt)
        changed += rows_affected(result)
    return changed
