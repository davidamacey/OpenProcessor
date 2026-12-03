"""The writes of an album share's activity: a comment, a like, a delete (chapter 15 INTERFACE section 4).

Every function takes a session inside the share's ``project_tx`` that may write, and never commits. One like per
(share, photo, author) is ``uq_share_activity_like``; a second like answers the first.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any, NamedTuple

from sqlalchemy import text


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession


class Written(NamedTuple):
    """The row a comment or a like became."""

    activity_key: int
    activity_id: uuid.UUID
    created_at: Any


# --- writes ---------------------------------------------------------------------------------------------

_INSERT_COMMENT = text(
    'INSERT INTO share_activity (project_id, share_key, photo_key, kind, author_user_key, body) '
    "VALUES (:p, :share, :photo, 'comment', :me, :body) RETURNING activity_key, activity_id, created_at"
)
# One like per (share, photo, author): uq_share_activity_like, a partial unique index over an expression, so the
# conflict target repeats the expression and the predicate.
_INSERT_LIKE = text(
    'INSERT INTO share_activity (project_id, share_key, photo_key, kind, author_user_key) '
    "VALUES (:p, :share, :photo, 'like', :me) "
    "ON CONFLICT (share_key, (coalesce(photo_key, 0)), author_user_key) WHERE kind = 'like' DO NOTHING "
    'RETURNING activity_key, activity_id, created_at'
)
_THE_LIKE = text(
    'SELECT activity_key, activity_id, created_at FROM share_activity '
    "WHERE share_key = :share AND kind = 'like' AND photo_key = :photo AND author_user_key = :me"
)
_DELETE = text(
    'DELETE FROM share_activity WHERE share_key = :share AND activity_id = :id '
    'AND (author_user_key = :me OR CAST(:owner AS boolean)) RETURNING activity_key'
)


async def insert_comment(
    session: AsyncSession,
    project: uuid.UUID,
    share: int,
    photo: int | None,
    author: int,
    body: str,
) -> Written:
    """Add a comment on the album (``photo`` ``None``) or on one of its photos."""
    row = (
        await session.execute(
            _INSERT_COMMENT,
            {'p': project, 'share': share, 'photo': photo, 'me': author, 'body': body},
        )
    ).one()
    return Written(*row)


async def insert_like(
    session: AsyncSession, project: uuid.UUID, share: int, photo: int, author: int
) -> tuple[Written, bool]:
    """Like a photo. A second like by the same person answers the first: ``(row, False)``."""
    bound = {'p': project, 'share': share, 'photo': photo, 'me': author}
    made = (await session.execute(_INSERT_LIKE, bound)).first()
    if made is not None:
        return Written(*made), True
    # The conflict means a like committed first (or this transaction wrote it): read it back.
    return Written(*(await session.execute(_THE_LIKE, bound)).one()), False


async def delete_activity(
    session: AsyncSession, share: int, activity_id: uuid.UUID, me: int, *, owner: bool
) -> bool:
    """Delete one line of the share's activity: the author's own, or any when ``owner``. ``False`` when there is
    no such line or it is not the person's to delete (the caller answers both the same way)."""
    found = await session.execute(
        _DELETE, {'share': share, 'id': activity_id, 'me': me, 'owner': owner}
    )
    return found.first() is not None
