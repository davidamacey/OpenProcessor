"""The plates read in one video and the kept still of one frame, for the video's detail panel (plan 15 section 4.5).

Both statements run inside the caller's ``project_tx`` and read by key: the tracks of a video by the primary key of
``video_object_tracks``, the plates of a track's best still by ``ix_video_still_boxes_parent``, the frame by
``uq_video_frames_time``. Every statement is bounded.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import text


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

PLATES_MAX: Final = 500
"""The most plate readings one video's panel lists."""
FRAME_TOLERANCE_S: Final = 0.0005
"""A frame's time is a ``real``; the caller names it in whole milliseconds, so it is matched within half of one."""

_PLATES = text(
    'SELECT t.track_no, t.class_name, t.start_s, t.end_s, r.text, r.text_tier, r.text_choice, '
    'r.text_disagreement, r.text_reader, r.box, f.t_s AS still_t_s, f.still_key IS NOT NULL AS still_kept, '
    '(SELECT jsonb_object_agg(x.reader, x.text) FROM still_box_texts x WHERE x.still_box_key = r.still_box_key '
    'AND x.project_id = :project AND x.text IS NOT NULL) AS texts '
    'FROM video_object_tracks t '
    "JOIN video_still_boxes r ON r.parent_still_box_key = t.best_still_box_key AND r.source = 'region' "
    'JOIN video_frames f ON f.video_frame_key = r.video_frame_key '
    'WHERE t.project_id = :project AND t.photo_key = :photo AND r.text IS NOT NULL '
    'ORDER BY t.start_s, t.track_no, r.ordinal LIMIT :cap'
)


async def plates_of_video(
    session: AsyncSession, project: Any, photo_key: int
) -> Sequence[Mapping[str, Any]]:
    """The plate readings of the video's vehicle tracks, in the order the vehicles come into view, at most
    :data:`PLATES_MAX`."""
    rows = await session.execute(
        _PLATES, {'project': project, 'photo': photo_key, 'cap': PLATES_MAX}
    )
    return [dict(r) for r in rows.mappings()]


_STILL_KEY = text(
    'SELECT f.still_key FROM video_frames f WHERE f.project_id = :project AND f.photo_key = :photo '
    'AND f.t_s >= CAST(:low AS real) AND f.t_s <= CAST(:high AS real) AND f.still_key IS NOT NULL '
    'ORDER BY f.t_s LIMIT 1'
)


async def still_key_at(
    session: AsyncSession, project: Any, photo_key: int, t_ms: int
) -> str | None:
    """The derived key of the kept still of the frame at ``t_ms`` milliseconds, or ``None`` when the video has no
    kept still there."""
    seconds = t_ms / 1000
    row = (
        await session.execute(
            _STILL_KEY,
            {
                'project': project,
                'photo': photo_key,
                'low': seconds - FRAME_TOLERANCE_S,
                'high': seconds + FRAME_TOLERANCE_S,
            },
        )
    ).first()
    return None if row is None else str(row.still_key)
