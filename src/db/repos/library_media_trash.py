"""The trash of GPX tracks: the acts, the lists, the counts, the expiry probe and the statements the erasure
runner's track chunks run, and the counts of the videos an empty will erase.

Every function takes a session inside ``project_tx`` (the runner's chunk: the deployment transaction)
and never commits. A GPX track carries ``trashed_at`` (migration 0019f); an embedded track follows its
video. A video is a photo (chapter 14): its trash is the photo trash, so only its count is read here.
Every statement names its index: ``ix_media_tracks_trashed`` (partial: only trashed rows) for the list,
count, expiry and the chunk page; ``uq_media_tracks_track_id`` for the acts; the primary key for the
locks; ``ix_media_tracks_video`` for a video's embedded tracks; ``ix_photo_state_trashed`` for the count
of trashed videos.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import ARRAY, BigInteger, bindparam, text
from sqlalchemy.dialects.postgresql import UUID


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

_KEYS = ARRAY(BigInteger())
_IDS = ARRAY(UUID(as_uuid=True))
LIST_CAP = 10_001
"""Counts stop here: the list rule of the storage design is a cap of 10,000 with a flag."""


_ACTS = {
    True: text(
        'UPDATE media_tracks SET trashed_at = now() WHERE project_id = :p AND track_id = ANY(:ids) '
        'AND video_key IS NULL AND trashed_at IS NULL RETURNING track_key AS key'
    ).bindparams(bindparam('ids', type_=_IDS)),
    False: text(
        'UPDATE media_tracks SET trashed_at = NULL WHERE project_id = :p AND track_id = ANY(:ids) '
        'AND video_key IS NULL AND trashed_at IS NOT NULL RETURNING track_key AS key'
    ).bindparams(bindparam('ids', type_=_IDS)),
}
_EMBEDDED = text(
    'SELECT track_id FROM media_tracks WHERE project_id = :p AND track_id = ANY(:ids) '
    'AND video_key IS NOT NULL'
).bindparams(bindparam('ids', type_=_IDS))


async def embedded_track_ids(
    session: AsyncSession, project: uuid.UUID, ids: Sequence[uuid.UUID]
) -> list[uuid.UUID]:
    """Which of these track ids are a video's embedded tracks (``uq_media_tracks_track_id``)."""
    return [r.track_id for r in await session.execute(_EMBEDDED, {'p': project, 'ids': list(ids)})]


async def set_trashed(
    session: AsyncSession, project: uuid.UUID, ids: Sequence[uuid.UUID], *, trash: bool
) -> list[int]:
    """Trash (or restore) the GPX tracks with these wire ids, one statement; the keys that changed. A
    track already in the asked state, another project's id and an unknown id change nothing. The
    ``UPDATE`` takes the row lock the erase chunk's ``FOR UPDATE`` also takes."""
    if not ids:
        return []
    rows = await session.execute(_ACTS[trash], {'p': project, 'ids': list(ids)})
    return sorted(int(r.key) for r in rows)


_WOULD_CHANGE = {
    True: text(
        'SELECT count(*) FROM media_tracks WHERE project_id = :p AND track_id = ANY(:ids) '
        'AND video_key IS NULL AND trashed_at IS NULL'
    ).bindparams(bindparam('ids', type_=_IDS)),
    False: text(
        'SELECT count(*) FROM media_tracks WHERE project_id = :p AND track_id = ANY(:ids) '
        'AND video_key IS NULL AND trashed_at IS NOT NULL'
    ).bindparams(bindparam('ids', type_=_IDS)),
}


async def count_changing(
    session: AsyncSession, project: uuid.UUID, ids: Sequence[uuid.UUID], *, trash: bool
) -> int:
    """What :func:`set_trashed` would change (a dry run)."""
    if not ids:
        return 0
    return int(
        (await session.execute(_WOULD_CHANGE[trash], {'p': project, 'ids': list(ids)})).scalar_one()
    )


@dataclass(frozen=True)
class TrackTrashRow:
    """One trashed track of a list: the wire id, a name to show and when it was trashed."""

    wire_id: uuid.UUID
    key: int
    trashed_at: dt.datetime
    file_name: str
    when_utc: dt.datetime | None
    n_points: int


_TRACK_PAGE = (
    'SELECT track_id AS wire, track_key AS key, trashed_at, file_name AS name, '
    'start_utc AS when_utc, n_points FROM media_tracks '
    'WHERE project_id = :p AND trashed_at IS NOT NULL'
)
_AFTER = ' AND (trashed_at, track_key) < (:at, :after_key)'
_ORDER = ' ORDER BY trashed_at DESC, track_key DESC LIMIT :n'


async def trash_page(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    after: tuple[dt.datetime, int] | None,
    limit: int,
) -> list[TrackTrashRow]:
    """The trashed tracks, newest trashed first, after ``(trashed_at, key)`` (keyset on the
    partial trash index in its own order); ``limit`` rows."""
    params: dict[str, Any] = {'p': project, 'n': limit}
    if after is not None:
        params.update(at=after[0], after_key=after[1])
    rows = await session.execute(
        text(_TRACK_PAGE + (_AFTER if after else '') + _ORDER),
        params,
    )
    return [
        TrackTrashRow(r.wire, r.key, r.trashed_at, r.name, r.when_utc, r.n_points) for r in rows
    ]


@dataclass(frozen=True)
class MediaCounts:
    """What emptying the trash up to a watermark erases besides what the photo count holds: the videos
    among the trashed photos, the GPX tracks and the points of both kinds of track."""

    n_videos: int
    n_tracks: int
    n_track_points: int


# One statement per table, each on its partial trash index; the points are the sum of the stored
# counts (n_points is the number of rows the row owns), so no point row is read. The videos are the
# trashed photos of the video kind (``ix_photo_state_trashed``), their embedded tracks by
# ``uq_library_videos_photo`` and ``ix_media_tracks_video``.
_COUNTS = text(
    """SELECT
 (SELECT count(*) FROM photo_state WHERE project_id = :p AND trashed_at IS NOT NULL
   AND trashed_at <= :w AND media_kind = 'video') AS n_videos,
 (SELECT count(*) FROM media_tracks WHERE project_id = :p AND trashed_at IS NOT NULL
   AND trashed_at <= :w) AS n_tracks,
 (SELECT COALESCE(sum(n_points), 0) FROM media_tracks WHERE project_id = :p
   AND trashed_at IS NOT NULL AND trashed_at <= :w)
 + (SELECT COALESCE(sum(t.n_points), 0) FROM photo_state s
    JOIN library_videos v ON v.photo_key = s.photo_key
    JOIN media_tracks t ON t.video_key = v.video_key
    WHERE s.project_id = :p AND s.trashed_at IS NOT NULL AND s.trashed_at <= :w
    AND s.media_kind = 'video') AS n_points"""
)


async def media_counts(
    session: AsyncSession, project: uuid.UUID, watermark: dt.datetime
) -> MediaCounts:
    """The videos, GPX tracks and track points an empty up to ``watermark`` erases."""
    row = (await session.execute(_COUNTS, {'p': project, 'w': watermark})).one()
    return MediaCounts(int(row.n_videos), int(row.n_tracks), int(row.n_points))


_TOTAL = text(
    'SELECT count(*) FROM (SELECT 1 FROM media_tracks WHERE project_id = :p '  # nosec B608  fixed text
    f'AND trashed_at IS NOT NULL LIMIT {LIST_CAP}) c'
)


async def trash_total(session: AsyncSession, project: uuid.UUID) -> int:
    """The trashed tracks counted to :data:`LIST_CAP` (the partial trash index)."""
    return int((await session.execute(_TOTAL, {'p': project})).scalar_one())


_EXPIRED = text(
    'SELECT 1 FROM media_tracks WHERE project_id = :p AND trashed_at IS NOT NULL '
    'AND trashed_at < :cutoff LIMIT 1'
)


async def has_expired_media(session: AsyncSession, project: uuid.UUID, cutoff: dt.datetime) -> bool:
    """Whether any trashed GPX track of the project is older than ``cutoff``: one row from the
    partial trash index (a trashed photo or video is the photo trash's own probe)."""
    return (await session.execute(_EXPIRED, {'p': project, 'cutoff': cutoff})).first() is not None


# --- the erasure runner's chunks -------------------------------------------------------------------
@dataclass(frozen=True)
class LockedTrack:
    """A GPX track of a chunk: its key and the SHA-256 of the file it was read from."""

    key: int
    source_sha256: bytes | None = None


_PAGE = text(
    'SELECT track_key AS key, source_sha256 AS sha FROM media_tracks '
    'WHERE project_id = :p AND video_key IS NULL AND trashed_at IS NOT NULL AND trashed_at <= :w '
    'ORDER BY trashed_at, track_key LIMIT :n'
)


async def chunk_page(
    session: AsyncSession, project: uuid.UUID, watermark: dt.datetime, limit: int
) -> list[LockedTrack]:
    """The first trashed tracks up to the watermark, oldest first (the partial index read backwards),
    not yet locked: erased rows are gone, so each chunk reads from the start."""
    rows = await session.execute(_PAGE, {'p': project, 'w': watermark, 'n': limit})
    return [LockedTrack(int(r.key), r.sha) for r in rows]


_LOCK_TRACKS = text(
    'SELECT track_key, source_sha256 FROM media_tracks WHERE project_id = :p '
    'AND track_key = ANY(:keys) AND video_key IS NULL AND trashed_at IS NOT NULL AND trashed_at <= :w '
    'ORDER BY track_key FOR UPDATE'
).bindparams(bindparam('keys', type_=_KEYS))


async def lock_tracks_for_erase(
    session: AsyncSession, project: uuid.UUID, keys: Sequence[int], watermark: dt.datetime
) -> list[LockedTrack]:
    """Rank 9 of the lock order (after the photos, a video's among them): the GPX tracks still trashed
    at the watermark, ``FOR UPDATE`` in key order. The check follows the lock, so a restore that
    committed first keeps its row."""
    rows = await session.execute(
        _LOCK_TRACKS, {'p': project, 'keys': sorted(set(keys)), 'w': watermark}
    )
    return [
        LockedTrack(r.track_key, bytes(r.source_sha256) if r.source_sha256 else None) for r in rows
    ]


_TRACK_POINTS = text(
    'SELECT COALESCE(sum(n_points), 0) FROM media_tracks WHERE track_key = ANY(:keys)'
).bindparams(bindparam('keys', type_=_KEYS))
_DELETE_TRACKS = text(
    'DELETE FROM media_tracks WHERE project_id = :p AND track_key = ANY(:keys)'
).bindparams(bindparam('keys', type_=_KEYS))


async def track_points_of(session: AsyncSession, track_keys: Sequence[int]) -> int:
    """The points of these tracks (the stored counts)."""
    return int(
        (await session.execute(_TRACK_POINTS, {'keys': sorted(set(track_keys))})).scalar_one()
    )


async def delete_tracks(session: AsyncSession, project: uuid.UUID, keys: Sequence[int]) -> int:
    """The root delete of the chunk's locked tracks; their points follow by ``ON DELETE CASCADE``."""
    result = await session.execute(_DELETE_TRACKS, {'p': project, 'keys': sorted(set(keys))})
    return int(result.rowcount)  # type: ignore[attr-defined]  # a DML result


# --- the videos among a chunk of photos ------------------------------------------------------------
@dataclass(frozen=True)
class VideosOfChunk:
    """The videos among the photos of an erase chunk, read before the photo delete takes their rows."""

    photo_keys: tuple[int, ...]
    n_track_points: int
    """The points of their embedded tracks, which the delete cascades through ``library_videos``."""


_VIDEO_KEYS = text(
    'SELECT photo_key FROM photo_state WHERE project_id = :p AND photo_key = ANY(:keys) '
    "AND media_kind = 'video'"
).bindparams(bindparam('keys', type_=_KEYS))
_EMBEDDED_POINTS = text(
    'SELECT COALESCE(sum(t.n_points), 0) FROM library_videos v '
    'JOIN media_tracks t ON t.video_key = v.video_key WHERE v.photo_key = ANY(:keys)'
).bindparams(bindparam('keys', type_=_KEYS))


async def videos_among(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> VideosOfChunk:
    """Which of these photos are videos (``pk_photo_state``) and the points of their embedded tracks
    (``uq_library_videos_photo``, ``ix_media_tracks_video``), in the chunk's transaction."""
    wanted = sorted(set(photo_keys))
    found = await session.execute(_VIDEO_KEYS, {'p': project, 'keys': wanted})
    videos = tuple(sorted(int(r.photo_key) for r in found))
    if not videos:
        return VideosOfChunk((), 0)
    points = await session.execute(_EMBEDDED_POINTS, {'keys': list(videos)})
    return VideosOfChunk(videos, int(points.scalar_one()))
