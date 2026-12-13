"""``video_highlights``: the writer of a video's highlight (one row per video, by its primary key).

Every function takes a session inside ``project_tx`` and never commits. The reads are
:mod:`src.db.repos.video_highlight_reads`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import text


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

# upsert kept as written: computed_at moves on every write, which the unchanged-row guard would skip
SAVE_SQL = text(
    'INSERT INTO video_highlights (project_id, photo_key, start_s, end_s, score, reasons, method, computed_at) '
    'VALUES (:project, :photo_key, :start_s, :end_s, :score, :reasons, :method, now()) '
    'ON CONFLICT (photo_key) DO UPDATE SET start_s = EXCLUDED.start_s, end_s = EXCLUDED.end_s, '
    'score = EXCLUDED.score, reasons = EXCLUDED.reasons, method = EXCLUDED.method, computed_at = now()'
)
DROP_SQL = text(
    'DELETE FROM video_highlights WHERE photo_key = :photo_key AND project_id = :project'
)


async def save(
    session: AsyncSession,
    project: uuid.UUID,
    photo_key: int,
    *,
    start_s: float,
    end_s: float,
    score: float,
    reasons: Sequence[str],
    method: str,
) -> None:
    """Write the video's highlight, replacing an earlier one."""
    await session.execute(
        SAVE_SQL,
        {
            'project': project,
            'photo_key': photo_key,
            'start_s': start_s,
            'end_s': end_s,
            'score': score,
            'reasons': list(reasons),
            'method': method,
        },
    )


async def drop(session: AsyncSession, project: uuid.UUID, photo_key: int) -> None:
    """Remove the video's highlight (a rule now leaves the video out of created outputs)."""
    await session.execute(DROP_SQL, {'photo_key': photo_key, 'project': project})
