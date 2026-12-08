"""What a memory reads of the videos among its photos: the span each could play and whether it has sound.

Every function takes a session inside ``project_tx``. Statements and the index each uses (plan test:
``tests/db/test_memory_clip_plans.py``):

* ``VIDEOS_SQL``: ``photo_state`` by its primary key ``photo_key`` (``media_kind`` is a filter on the
  fetched row), ``library_videos`` by ``uq_library_videos_photo`` and ``video_highlights`` by its primary
  key ``photo_key``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import text


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

VIDEOS_SQL = text(
    'SELECT s.photo_key, v.duration_s, (v.audio_codec IS NOT NULL) AS has_audio, '
    "(s.trim ->> 'start_s')::real AS trim_start_s, (s.trim ->> 'end_s')::real AS trim_end_s, "
    'h.start_s AS highlight_start_s, h.end_s AS highlight_end_s '
    'FROM photo_state s '
    'JOIN library_videos v ON v.photo_key = s.photo_key '
    'LEFT JOIN video_highlights h ON h.photo_key = s.photo_key AND h.project_id = s.project_id '
    "WHERE s.photo_key = ANY(:keys) AND s.project_id = :project AND s.media_kind = 'video' "
    'AND v.container IS NOT NULL'
)


@dataclass(frozen=True)
class VideoClipFacts:
    """One video of a memory: its length, whether its file has a sound stream, the span a person kept
    (``trim_*``) and the span chosen as its highlight (``highlight_*``); a span is ``None`` when absent."""

    photo_key: int
    duration_s: float | None
    has_audio: bool
    trim: tuple[float, float] | None
    highlight: tuple[float, float] | None


def _span(start: float | None, end: float | None) -> tuple[float, float] | None:
    return None if start is None or end is None else (float(start), float(end))


async def video_facts(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> list[VideoClipFacts]:
    """The facts of the videos among ``photo_keys`` (a photo is absent); a video the scan stored no
    container for is absent too, since nothing can read it."""
    if not photo_keys:
        return []
    rows = await session.execute(VIDEOS_SQL, {'keys': list(photo_keys), 'project': project})
    return [
        VideoClipFacts(
            r.photo_key,
            None if r.duration_s is None else float(r.duration_s),
            bool(r.has_audio),
            _span(r.trim_start_s, r.trim_end_s),
            _span(r.highlight_start_s, r.highlight_end_s),
        )
        for r in rows
    ]
