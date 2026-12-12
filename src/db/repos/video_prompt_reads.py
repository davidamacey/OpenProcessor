"""The reads of the prompt pass over a video's kept stills (plan 13, card VC8).

Every statement runs in the library's ``project_tx`` (row-level security adds the project) and reads by key set: the
kept stills of one video in the order of ``uq_video_frames_time`` (``photo_key``, ``t_s``) behind a keyset cursor on
the time, never ``OFFSET``; the classes the video's other finders put on a page of stills by the leading column of the
unique key of ``video_still_boxes`` (``video_frame_key``). The pass writes through
:func:`~src.db.repos.video_still_boxes.replace_still_boxes`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import ARRAY, BigInteger, Text, bindparam, text


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

FIRST_STILL_AFTER_S = -1.0
"""The cursor of the first page: before every frame time."""
OTHER_SOURCES: tuple[str, ...] = ('object', 'pose')
"""The still-box sources whose classes tell the gate what is in a still (the prompt pass's own boxes do not)."""

_PAGE = text(
    """
    SELECT video_frame_key, t_s, still_key
    FROM video_frames
    WHERE photo_key = :photo AND still_key IS NOT NULL
      AND t_s > CAST(:after_t AS real)
    ORDER BY t_s
    LIMIT :limit
    """
)

_CLASSES = text(
    """
    SELECT DISTINCT video_frame_key, class_name
    FROM video_still_boxes
    WHERE video_frame_key = ANY(:frames) AND source = ANY(:sources)
    """
).bindparams(
    bindparam('frames', type_=ARRAY(BigInteger())),
    bindparam('sources', type_=ARRAY(Text())),
)


@dataclass(frozen=True)
class KeptStill:
    """A kept still of a video: its frame row, its time and where its JPEG is."""

    video_frame_key: int
    t_s: float
    still_key: str


async def kept_stills_page(
    session: AsyncSession, photo_key: int, *, after_t: float, limit: int
) -> list[KeptStill]:
    """The next up to ``limit`` kept stills of the video ``photo_key`` after the time ``after_t`` (use
    :data:`FIRST_STILL_AFTER_S` for the first page), in time order."""
    rows = await session.execute(_PAGE, {'photo': photo_key, 'after_t': after_t, 'limit': limit})
    return [KeptStill(r.video_frame_key, float(r.t_s), r.still_key) for r in rows]


async def classes_on_stills(
    session: AsyncSession, frames: Sequence[int]
) -> dict[int, tuple[str, ...]]:
    """The class names the objects and the people of the model put on each of ``frames`` (one statement; a frame
    with none is not in the answer), sorted."""
    if not frames:
        return {}
    found: dict[int, list[str]] = {}
    rows = await session.execute(
        _CLASSES, {'frames': sorted(frames), 'sources': list(OTHER_SOURCES)}
    )
    for r in rows:
        found.setdefault(r.video_frame_key, []).append(r.class_name)
    return {frame: tuple(sorted(names)) for frame, names in found.items()}
