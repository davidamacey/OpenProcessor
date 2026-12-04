"""What the highlight job reads of a video's analysis: its sampled frames and the faces in them.

Every function takes a session inside ``project_tx``. Statements and the index each uses (plan tests:
``tests/db/test_video_plans.py``):

* ``frames_of``: ``uq_video_frames_time`` (``photo_key``, ``t_s``), one range of the video's frames in time order;
* ``faces_by_frame``: ``ix_faces_photo_key`` (the foreign key index of ``faces.photo_key``), the video's faces
  grouped by their frame in one statement.

Both are bounded: a video is at most :data:`FRAMES_MAX` frames, and a frame is one row of the second statement.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from sqlalchemy import text


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

FRAMES_MAX: Final = 50_000
"""The most frames one video's highlight reads (a frame a second is 14 hours)."""


@dataclass(frozen=True)
class FrameRow:
    """One sampled frame with what the analysis measured."""

    video_frame_key: int
    t_s: float
    segment_no: int
    quality: float | None
    motion: float | None


@dataclass(frozen=True)
class FaceStats:
    """The faces of one frame: the largest one's share of the frame and the share of open eyes."""

    face_area: float
    eyes_open: float | None


FRAMES_SQL = text(
    'SELECT video_frame_key, t_s, segment_no, quality, motion FROM video_frames '
    'WHERE photo_key = :photo AND project_id = :project ORDER BY t_s LIMIT :cap'
)
FACES_SQL = text(
    'SELECT video_frame_key, max((bbox[3] - bbox[1]) * (bbox[4] - bbox[2])) AS area, '
    'count(*) FILTER (WHERE eyes_open) AS open_n, count(eyes_open) AS known_n '
    'FROM faces WHERE photo_key = :photo AND project_id = :project AND video_frame_key IS NOT NULL '
    'GROUP BY video_frame_key'
)


async def frames_of(session: AsyncSession, project: uuid.UUID, photo_key: int) -> list[FrameRow]:
    """The video's sampled frames in time order, at most :data:`FRAMES_MAX`."""
    rows = await session.execute(
        FRAMES_SQL, {'photo': photo_key, 'project': project, 'cap': FRAMES_MAX}
    )
    return [FrameRow(*r) for r in rows]


async def faces_by_frame(
    session: AsyncSession, project: uuid.UUID, photo_key: int
) -> dict[int, FaceStats]:
    """For each frame of the video that has a face: the largest face's area and the share of faces with open eyes
    among those the detector judged (``None`` when none was judged)."""
    rows = await session.execute(FACES_SQL, {'photo': photo_key, 'project': project})
    return {
        r.video_frame_key: FaceStats(
            float(r.area), None if r.known_n == 0 else r.open_n / r.known_n
        )
        for r in rows
    }
