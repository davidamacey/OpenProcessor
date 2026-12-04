"""What a video's trim reads: its folded span in ``photo_state``.

Every function takes a session inside ``project_tx``. One statement, by the primary key ``pk_photo_state``
(plan test: ``tests/db/test_video_plans.py``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy import text


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

TRIM_SQL = text(
    'SELECT trim FROM photo_state WHERE photo_key = :photo_key AND project_id = :project'
)


async def trim_of(
    session: AsyncSession, project: uuid.UUID, photo_key: int
) -> dict[str, Any] | None:
    """The folded trim of a video (``start_s``, ``end_s``, ``revision``), or ``None`` when it has none."""
    found = (
        await session.execute(TRIM_SQL, {'photo_key': photo_key, 'project': project})
    ).scalar_one_or_none()
    return None if found is None else dict(found)
