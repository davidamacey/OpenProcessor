"""``video_playables``: one row per prepared copy of a video (a remux or a transcode).

Every function takes a session already inside a project transaction (the cache eviction a
deployment transaction) and never commits. A job writes its row by ``playable_key``, an identity
value never reused, so a late job of a replaced attempt matches no row and writes nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import text

from src.domain.video_codec import VideoFacts


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class JobPlayable:
    """The row a job prepares and the video it prepares it from."""

    playable_key: int
    video_key: int
    video_id: uuid.UUID
    path: str
    source_state: str
    facts: VideoFacts


# The unique index uq_video_playables_video_mode and uq_library_videos_video_id: the video is
# named by the job's params, the job id only proves this is still the row that job was made for.
_FOR_JOB = text(
    'SELECT p.playable_key, v.video_key, v.video_id, v.path, v.source_state, v.container, v.codec, '
    'v.codec_string, v.audio_codec, v.bit_depth, v.transfer, v.width, v.height, v.rotation_deg, '
    'v.frame_rate, v.size_bytes, v.duration_s '
    'FROM library_videos v JOIN video_playables p ON p.video_key = v.video_key '
    'WHERE v.project_id = :project AND v.video_id = :video_id AND p.project_id = :project '
    'AND p.mode = :mode AND p.job_id = :job_id'
)
_PROGRESS = text(
    'UPDATE video_playables SET ready_s = :ready_s, bytes = :bytes, updated_at = now() '
    "WHERE playable_key = :key AND state = 'preparing' RETURNING playable_key"
)
_READY = text(
    "UPDATE video_playables SET state = 'ready', ready_s = :ready_s, bytes = :bytes, "
    "failure = NULL, updated_at = now() WHERE playable_key = :key AND state = 'preparing' "
    'RETURNING playable_key'
)
_FAILED = text(
    "UPDATE video_playables SET state = 'failed', failure = :reason, ready_s = NULL, bytes = 0, "
    "updated_at = now() WHERE playable_key = :key AND state = 'preparing' RETURNING playable_key"
)


async def get_for_job(
    session: AsyncSession, project: uuid.UUID, video_id: uuid.UUID, mode: str, job_id: uuid.UUID
) -> JobPlayable | None:
    """The row ``job_id`` was started for with its video, or ``None`` when the row was replaced."""
    row = (
        await session.execute(
            _FOR_JOB, {'project': project, 'video_id': video_id, 'mode': mode, 'job_id': job_id}
        )
    ).one_or_none()
    if row is None:
        return None
    facts = VideoFacts(
        container=row.container,
        codec=row.codec,
        codec_string=row.codec_string,
        audio_codec=row.audio_codec,
        bit_depth=row.bit_depth,
        transfer=row.transfer,
        width=row.width,
        height=row.height,
        rotation_deg=row.rotation_deg,
        frame_rate=row.frame_rate,
        size_bytes=row.size_bytes,
        duration_s=row.duration_s,
    )
    return JobPlayable(
        row.playable_key, row.video_key, row.video_id, row.path, row.source_state, facts
    )


async def set_progress(
    session: AsyncSession, playable_key: int, ready_s: float, size_bytes: int
) -> bool:
    """Record how much is playable and how many bytes the folder holds; ``False``: no preparing row."""
    result = await session.execute(
        _PROGRESS, {'key': playable_key, 'ready_s': ready_s, 'bytes': size_bytes}
    )
    return result.first() is not None


async def set_ready(
    session: AsyncSession, playable_key: int, ready_s: float, size_bytes: int
) -> bool:
    """The copy is complete; ``False``: the row is gone or no longer preparing."""
    result = await session.execute(
        _READY, {'key': playable_key, 'ready_s': ready_s, 'bytes': size_bytes}
    )
    return result.first() is not None


async def set_failed(session: AsyncSession, playable_key: int, reason: str) -> bool:
    """The attempt failed for ``reason`` (a ``PLAYABLE_FAILURES`` word); its bytes are released."""
    result = await session.execute(_FAILED, {'key': playable_key, 'reason': reason})
    return result.first() is not None
