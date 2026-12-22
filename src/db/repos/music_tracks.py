"""``music_tracks``: the library's list and uploads, the beat analysis job's reads and writes.

Every function takes a session already inside a project transaction and never commits. The index each
statement uses is named above it; ``tests/db/test_library_advanced_plans.py`` reads the plans. A library
holds at most :data:`MAX_TRACKS` tracks, so its whole list is one bounded read.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from sqlalchemy import text


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

MAX_TRACKS: Final = 500
_COLUMNS: Final = (
    'music_track_key, track_id, title, artist, mood, licence, licence_url, attribution, storage_key, '
    'duration_s, bpm, beats_key, analysed_at, analysis_attempted_at'
)


@dataclass(frozen=True)
class TrackFile:
    """A track and where its audio is stored."""

    music_track_key: int
    storage_key: str


@dataclass(frozen=True)
class TrackRow:
    """One track as the library lists it."""

    music_track_key: int
    track_id: uuid.UUID
    title: str
    artist: str
    mood: str | None
    licence: str
    licence_url: str
    attribution: str | None
    storage_key: str
    duration_s: float
    bpm: float | None
    beats_key: str | None
    analysed_at: dt.datetime | None
    analysis_attempted_at: dt.datetime | None


@dataclass(frozen=True)
class NewTrack:
    """A track to insert: its length is 0 until the analysis measures it (a starter track carries the
    length its manifest lists)."""

    track_id: uuid.UUID
    title: str
    artist: str
    mood: str | None
    licence: str
    licence_url: str
    attribution: str | None
    storage_key: str
    duration_s: float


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
# The prefix (project_id) of uq_music_tracks_track_id; a project holds at most MAX_TRACKS rows.
_LIST = text(
    f'SELECT {_COLUMNS} FROM music_tracks WHERE project_id = :project '  # nosec B608  constant fragments; values are bound
    'ORDER BY music_track_key LIMIT :n'
)
# Unique index uq_music_tracks_track_id.
_GET = text(
    f'SELECT {_COLUMNS} FROM music_tracks WHERE project_id = :project '  # nosec B608  constant fragments; values are bound
    'AND track_id = :track_id'
)
_BEATS = text(
    'SELECT beats_key FROM music_tracks WHERE project_id = :project AND track_id = :track_id'
)
# The prefix (project_id) of uq_music_tracks_track_id.
_HAVE = text(
    'SELECT storage_key FROM music_tracks WHERE project_id = :project '
    'AND storage_key = ANY(CAST(:keys AS text[]))'
)
# Unique index uq_music_tracks_track_id, read in index order up to the cap: the count never needs
# more than MAX_TRACKS rows, so it stays bounded however many rows the table holds.
_COUNT = text(
    'SELECT count(*) FROM (SELECT 1 FROM music_tracks WHERE project_id = :project '
    'ORDER BY track_id LIMIT :n) t'
)
_INSERT = text(
    'INSERT INTO music_tracks (project_id, track_id, title, artist, mood, licence, licence_url, '
    'attribution, storage_key, duration_s) VALUES (:project, :track_id, :title, :artist, :mood, '
    ':licence, :licence_url, :attribution, :storage_key, :duration_s)'
)
# Unique index uq_music_tracks_track_id.
_QUEUED = text(
    'UPDATE music_tracks SET analysis_attempted_at = now() '
    'WHERE project_id = :project AND track_id = :track_id'
)
# The primary key.
_DELETE = text('DELETE FROM music_tracks WHERE music_track_key = :key')
# One writer at a time per library: the starter set and the room check are check-then-insert.
_LOCK = text('SELECT pg_advisory_xact_lock(hashtextextended(:name, 0))')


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


async def mark_analysis_attempted(
    session: AsyncSession, project: uuid.UUID, track_id: uuid.UUID
) -> None:
    """Record that the analysis of a track has run (whatever it found)."""
    await session.execute(_QUEUED, {'project': project, 'track_id': track_id})


async def list_all(session: AsyncSession, project: uuid.UUID) -> list[TrackRow]:
    """The library's tracks, oldest first (at most :data:`MAX_TRACKS`)."""
    rows = await session.execute(_LIST, {'project': project, 'n': MAX_TRACKS})
    return [TrackRow(**dict(r._mapping)) for r in rows]


async def get(session: AsyncSession, project: uuid.UUID, track_id: uuid.UUID) -> TrackRow | None:
    """One track, or ``None`` when the library has no such track."""
    row = (await session.execute(_GET, {'project': project, 'track_id': track_id})).one_or_none()
    return None if row is None else TrackRow(**dict(row._mapping))


async def beats_key_of(
    session: AsyncSession, project: uuid.UUID, track_id: uuid.UUID
) -> str | None:
    """The store key of a track's beats file; ``None`` for an unknown or not yet analysed track."""
    return (
        await session.execute(_BEATS, {'project': project, 'track_id': track_id})
    ).scalar_one_or_none()


async def _lock(session: AsyncSession, project: uuid.UUID) -> None:
    await session.execute(_LOCK, {'name': f'music_tracks:{project}'})


def _values(project: uuid.UUID, new: NewTrack) -> dict[str, object]:
    return {
        'project': project,
        'track_id': new.track_id,
        'title': new.title,
        'artist': new.artist,
        'mood': new.mood,
        'licence': new.licence,
        'licence_url': new.licence_url,
        'attribution': new.attribution,
        'storage_key': new.storage_key,
        'duration_s': new.duration_s,
    }


async def add_missing(
    session: AsyncSession, project: uuid.UUID, wanted: Sequence[NewTrack]
) -> None:
    """Insert the tracks of ``wanted`` whose file key the library does not hold yet (the starter set on
    first use); two callers at once insert each track once."""
    await _lock(session, project)
    have = set(
        (
            await session.execute(
                _HAVE, {'project': project, 'keys': [t.storage_key for t in wanted]}
            )
        ).scalars()
    )
    for new in wanted:
        if new.storage_key not in have:
            await session.execute(_INSERT, _values(project, new))


async def add_if_room(session: AsyncSession, project: uuid.UUID, new: NewTrack) -> bool:
    """Insert ``new`` unless the library already holds :data:`MAX_TRACKS`; whether it was inserted."""
    await _lock(session, project)
    held = (await session.execute(_COUNT, {'project': project, 'n': MAX_TRACKS})).scalar_one()
    if held >= MAX_TRACKS:
        return False
    await session.execute(_INSERT, _values(project, new))
    return True


async def delete(session: AsyncSession, key: int) -> None:
    """Remove a track's row; renders made with it keep their file and lose the link."""
    await session.execute(_DELETE, {'key': key})
