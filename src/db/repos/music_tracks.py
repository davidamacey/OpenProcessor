"""``music_tracks`` as the beat analysis job reads and writes it.

Every function takes a session already inside a project transaction and never commits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import text


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class TrackFile:
    """A track and where its audio is stored."""

    music_track_key: int
    storage_key: str


# Unique index uq_music_tracks_track_id (project_id, track_id).
_FILE = text(
    'SELECT music_track_key, storage_key FROM music_tracks '
    'WHERE project_id = :project AND track_id = :track_id'
)
# The primary key.
_ANALYSED = text(
    'UPDATE music_tracks SET bpm = :bpm, duration_s = :duration_s, beats_key = :beats_key, '
    'analysed_at = now() WHERE music_track_key = :key RETURNING music_track_key'
)


async def file_of(
    session: AsyncSession, project: uuid.UUID, track_id: uuid.UUID
) -> TrackFile | None:
    """The stored file of a track, or ``None`` when the library has no such track."""
    row = (await session.execute(_FILE, {'project': project, 'track_id': track_id})).one_or_none()
    return None if row is None else TrackFile(row.music_track_key, row.storage_key)


async def set_analysis(
    session: AsyncSession, key: int, *, bpm: float | None, duration_s: float, beats_key: str
) -> bool:
    """Store the result of the analysis; ``False`` when the track was deleted meanwhile."""
    done = await session.execute(
        _ANALYSED, {'key': key, 'bpm': bpm, 'duration_s': duration_s, 'beats_key': beats_key}
    )
    return done.first() is not None
