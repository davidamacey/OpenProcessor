"""What the video preview and the prepare-ahead tick read of a video's highlight.

Every function takes a session inside ``project_tx``. Statements and the index each uses (plan tests:
``tests/db/test_video_highlight_plans.py``):

* ``start_of``: ``video_highlights`` by its primary key ``photo_key``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import text


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

START_SQL = text(
    'SELECT start_s FROM video_highlights WHERE photo_key = :photo_key AND project_id = :project'
)


async def start_of(session: AsyncSession, project: uuid.UUID, photo_key: int) -> float | None:
    """The second the video's highlight starts at, or ``None`` when none was chosen yet."""
    start = (
        await session.execute(START_SQL, {'photo_key': photo_key, 'project': project})
    ).scalar_one_or_none()
    return None if start is None else float(start)
