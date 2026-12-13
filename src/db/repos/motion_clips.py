"""``motion_clips``: the stream facts of a Live photo's clip, by its still's ``photo_key`` (D-F2-1).

Every function takes a session inside ``project_tx`` and never commits. The one writer is
:func:`upsert_motion_clips`, called only by ``bundles.record_motion_members`` (a guard test keeps it so). The
statement is ``INSERT ... ON CONFLICT (photo_key)`` on the primary key.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

from src.db.models.library import MotionClip
from src.db.repos.upserts import upsert_distinct


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.video_codec import VideoFacts


@dataclass(frozen=True)
class NewMotionClip:
    """The clip of a still: the member file's key, the reader that read it and its facts."""

    photo_key: int
    storage_key: str
    tracks_reader: str
    facts: VideoFacts


async def upsert_motion_clips(
    session: AsyncSession, project_id: uuid.UUID, rows: Sequence[NewMotionClip]
) -> None:
    """Record the clips; a still that has one already takes the new file's facts (the last clip wins)."""
    await upsert_distinct(
        session,
        MotionClip,
        [
            {
                'project_id': project_id,
                'photo_key': r.photo_key,
                'storage_key': r.storage_key,
                'tracks_reader': r.tracks_reader,
                **asdict(r.facts),
            }
            for r in rows
        ],
        key=('photo_key',),
    )
