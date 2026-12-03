"""What the video preview and the prepare-ahead tick read of a video's highlight.

Every function takes a session inside ``project_tx``. Statements and the index each uses (plan tests:
``tests/db/test_video_highlight_plans.py``):

* ``start_of``: ``library_videos`` by its primary key, then ``video_highlights`` by its primary key ``photo_key``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import text


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

START_SQL = text(
    'SELECT h.start_s FROM library_videos v JOIN video_highlights h ON h.photo_key = v.photo_key '
    'WHERE v.video_key = :video_key AND h.project_id = :project'
)


async def start_of(session: AsyncSession, project: uuid.UUID, video_key: int) -> float | None:
    """The second the video's highlight starts at, or ``None`` when none was chosen yet."""
    start = (
        await session.execute(START_SQL, {'video_key': video_key, 'project': project})
    ).scalar_one_or_none()
    return None if start is None else float(start)
