"""The read behind ``GET {L}/colours``: how many photos have no colours yet.

``photos_without_colours``: ``photo_state`` of the project through its project index, each photo probed in
``photo_signals`` by its primary key; the count stops at ``cap`` + 1 photos, so a library that has none yet
is not walked to the end. A photo counts when it is in the library (not in the bin) and has no signals row
or one whose ``colours`` is NULL (not counted).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import text


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

WITHOUT_COLOURS_SQL = (
    'SELECT count(*) FROM (SELECT 1 FROM photo_state s '
    'WHERE s.project_id = :col_project AND s.trashed_at IS NULL '
    'AND NOT EXISTS (SELECT 1 FROM photo_signals g WHERE g.photo_key = s.photo_key '
    'AND g.colours IS NOT NULL) LIMIT :col_cap) t'
)


async def photos_without_colours(session: AsyncSession, project: uuid.UUID, cap: int) -> int:
    """The photos with no colours, at most ``cap + 1`` (one more than ``cap`` says "at least ``cap``")."""
    found = await session.execute(
        text(WITHOUT_COLOURS_SQL), {'col_project': project, 'col_cap': cap + 1}
    )
    return int(found.scalar_one())
