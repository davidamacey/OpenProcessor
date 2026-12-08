"""What the video preview, the prepare-ahead tick, the video page and the memories read of a video's highlight.

Every function takes a session inside ``project_tx``. Statements and the index each uses (plan tests:
``tests/db/test_video_highlight_plans.py`` and statement 10 of ``tests/db/test_video_plans.py``):

* ``start_of``: ``video_highlights`` by its primary key ``photo_key``;
* ``spans_of``: ``video_highlights`` by its primary key for a set of videos (one statement, never one per video).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import ARRAY, BigInteger, bindparam, text


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

START_SQL = text(
    'SELECT start_s FROM video_highlights WHERE photo_key = :photo_key AND project_id = :project'
)
SPANS_SQL = text(
    'SELECT photo_key, start_s, end_s, score, reasons FROM video_highlights '
    'WHERE photo_key = ANY(:keys) AND project_id = :project'
).bindparams(bindparam('keys', type_=ARRAY(BigInteger)))


@dataclass(frozen=True)
class HighlightSpan:
    """The span chosen for one video: seconds from its start, the score and the reason codes."""

    photo_key: int
    start_s: float
    end_s: float
    score: float
    reasons: tuple[str, ...]


async def start_of(session: AsyncSession, project: uuid.UUID, photo_key: int) -> float | None:
    """The second the video's highlight starts at, or ``None`` when none was chosen yet."""
    start = (
        await session.execute(START_SQL, {'photo_key': photo_key, 'project': project})
    ).scalar_one_or_none()
    return None if start is None else float(start)


async def spans_of(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> dict[int, HighlightSpan]:
    """The highlight of each of ``photo_keys`` that has one, by photo key."""
    if not photo_keys:
        return {}
    rows = await session.execute(SPANS_SQL, {'keys': sorted(set(photo_keys)), 'project': project})
    return {
        r.photo_key: HighlightSpan(
            r.photo_key, float(r.start_s), float(r.end_s), float(r.score), tuple(r.reasons)
        )
        for r in rows
    }
