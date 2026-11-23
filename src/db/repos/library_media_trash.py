"""The trash of videos and GPX tracks: the acts, the lists, the counts, the expiry probe and the
statements the erasure runner's media chunks run.

Every function takes a session inside ``project_tx`` (the runner's chunk: the deployment transaction)
and never commits. A video and a GPX track carry ``trashed_at`` (migration 0019f); an embedded track
follows its video. Every statement names its index: ``ix_library_videos_trashed`` and
``ix_media_tracks_trashed`` (both partial: only trashed rows) for the lists, counts, expiry and the chunk
page; ``uq_library_videos_video_id`` / ``uq_media_tracks_track_id`` for the acts; the primary keys for
the locks; ``ix_media_tracks_video`` for a video's embedded tracks.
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
VIDEO, TRACK = 'video', 'track'
_TABLE = {
    VIDEO: ('library_videos', 'video_key', 'video_id'),
    TRACK: ('media_tracks', 'track_key', 'track_id'),
}
MEDIA_KINDS = (VIDEO, TRACK)
LIST_CAP = 10_001
"""Counts stop here: the list rule of the storage design is a cap of 10,000 with a flag."""


def _acts(kind: str, *, trash: bool) -> Any:
    table, key, wire = _TABLE[kind]
    own = ' AND video_key IS NULL' if kind == TRACK else ''
    return text(
        f'UPDATE {table} SET trashed_at = {"now()" if trash else "NULL"} '  # nosec B608  fixed names
        f'WHERE project_id = :p AND {wire} = ANY(:ids) AND trashed_at IS {"NULL" if trash else "NOT NULL"}{own} '
        f'RETURNING {key} AS key'
    ).bindparams(bindparam('ids', type_=_IDS))


_ACTS = {(kind, trash): _acts(kind, trash=trash) for kind in MEDIA_KINDS for trash in (True, False)}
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
    session: AsyncSession,
    project: uuid.UUID,
    kind: str,
    ids: Sequence[uuid.UUID],
    *,
    trash: bool,
) -> list[int]:
    """Trash (or restore) the rows with these wire ids, one statement; the keys that changed. A row
    already in the asked state, another project's id and an unknown id change nothing. The
    ``UPDATE`` takes the row lock the erase chunk's ``FOR UPDATE`` also takes."""
    if not ids:
        return []
    rows = await session.execute(_ACTS[kind, trash], {'p': project, 'ids': list(ids)})
    return sorted(int(r.key) for r in rows)


def _would_change(kind: str, *, trash: bool) -> Any:
    table, _key, wire = _TABLE[kind]
    own = ' AND video_key IS NULL' if kind == TRACK else ''
    return text(
        f'SELECT count(*) FROM {table} WHERE project_id = :p AND {wire} = ANY(:ids) '  # nosec B608  fixed names
        f'AND trashed_at IS {"NULL" if trash else "NOT NULL"}{own}'
    ).bindparams(bindparam('ids', type_=_IDS))


async def count_changing(
    session: AsyncSession, project: uuid.UUID, kind: str, ids: Sequence[uuid.UUID], *, trash: bool
) -> int:
    """What :func:`set_trashed` would change (a dry run)."""
    if not ids:
        return 0
    return int(
        (
            await session.execute(
                _would_change(kind, trash=trash), {'p': project, 'ids': list(ids)}
            )
        ).scalar_one()
    )


@dataclass(frozen=True)
class MediaTrashRow:
    """One trashed row of a list: the wire id, a name to show and when it was trashed."""

    wire_id: uuid.UUID
    key: int
    trashed_at: dt.datetime
    file_name: str
    source_kind: str | None
    when_utc: dt.datetime | None
    seconds: float | None
    n_points: int | None


_VIDEO_PAGE = (
    'SELECT video_id AS wire, video_key AS key, trashed_at, path AS name, NULL AS source_kind, '
    'start_utc AS when_utc, duration_s AS seconds, NULL::integer AS n_points FROM library_videos '
    'WHERE project_id = :p AND trashed_at IS NOT NULL'
)
_TRACK_PAGE = (
    'SELECT track_id AS wire, track_key AS key, trashed_at, file_name AS name, source_kind, '
    'start_utc AS when_utc, NULL::real AS seconds, n_points FROM media_tracks '
    'WHERE project_id = :p AND trashed_at IS NOT NULL'
)
_AFTER = ' AND (trashed_at, {key}) < (:at, :after_key)'
_ORDER = ' ORDER BY trashed_at DESC, {key} DESC LIMIT :n'


async def trash_page(
    session: AsyncSession,
    project: uuid.UUID,
    kind: str,
    *,
    after: tuple[dt.datetime, int] | None,
    limit: int,
) -> list[MediaTrashRow]:
    """The kind's trashed rows, newest trashed first, after ``(trashed_at, key)`` (keyset on the
    partial trash index in its own order); ``limit`` rows."""
    key = _TABLE[kind][1]
    sql = (_VIDEO_PAGE if kind == VIDEO else _TRACK_PAGE) + (
        _AFTER.format(key=key) if after else ''
    )
    params: dict[str, Any] = {'p': project, 'n': limit}
    if after is not None:
        params.update(at=after[0], after_key=after[1])
    rows = await session.execute(text(sql + _ORDER.format(key=key)), params)  # nosec B608  fixed text
    return [
        MediaTrashRow(
            r.wire, r.key, r.trashed_at, r.name, r.source_kind, r.when_utc, r.seconds, r.n_points
        )
        for r in rows
    ]


@dataclass(frozen=True)
class MediaCounts:
    """What emptying the trash up to a watermark erases besides photos."""

    n_videos: int
    n_tracks: int
    n_track_points: int


# One statement per table, each on its partial trash index; the points are the sum of the stored
# counts (n_points is the number of rows the row owns), so no point row is read.
_COUNTS = text(
    """SELECT
 (SELECT count(*) FROM library_videos WHERE project_id = :p AND trashed_at IS NOT NULL
   AND trashed_at <= :w) AS n_videos,
 (SELECT count(*) FROM media_tracks WHERE project_id = :p AND trashed_at IS NOT NULL
   AND trashed_at <= :w) AS n_tracks,
 (SELECT COALESCE(sum(n_points), 0) FROM media_tracks WHERE project_id = :p
   AND trashed_at IS NOT NULL AND trashed_at <= :w)
 + (SELECT COALESCE(sum(t.n_points), 0) FROM library_videos v
    JOIN media_tracks t ON t.video_key = v.video_key
    WHERE v.project_id = :p AND v.trashed_at IS NOT NULL AND v.trashed_at <= :w) AS n_points"""
)


async def media_counts(
    session: AsyncSession, project: uuid.UUID, watermark: dt.datetime
) -> MediaCounts:
    """The videos, GPX tracks and track points an empty up to ``watermark`` erases."""
    row = (await session.execute(_COUNTS, {'p': project, 'w': watermark})).one()
    return MediaCounts(int(row.n_videos), int(row.n_tracks), int(row.n_points))


_TOTAL = {
    kind: text(
        f'SELECT count(*) FROM (SELECT 1 FROM {_TABLE[kind][0]} WHERE project_id = :p '  # nosec B608  fixed names
        f'AND trashed_at IS NOT NULL LIMIT {LIST_CAP}) c'
    )
    for kind in MEDIA_KINDS
}


async def trash_total(session: AsyncSession, project: uuid.UUID, kind: str) -> int:
    """The kind's trashed rows counted to :data:`LIST_CAP` (the partial trash index)."""
    return int((await session.execute(_TOTAL[kind], {'p': project})).scalar_one())


_EXPIRED = text(
    'SELECT 1 FROM library_videos WHERE project_id = :p AND trashed_at IS NOT NULL '
    'AND trashed_at < :cutoff UNION ALL '
    'SELECT 1 FROM media_tracks WHERE project_id = :p AND trashed_at IS NOT NULL '
    'AND trashed_at < :cutoff LIMIT 1'
)


async def has_expired_media(session: AsyncSession, project: uuid.UUID, cutoff: dt.datetime) -> bool:
    """Whether any trashed video or GPX track of the project is older than ``cutoff``: one row from
    the two partial trash indexes."""
    return (await session.execute(_EXPIRED, {'p': project, 'cutoff': cutoff})).first() is not None


# --- the erasure runner's chunks -------------------------------------------------------------------
@dataclass(frozen=True)
class LockedMedia:
    """A row of a chunk: its key, and for a video its file key and size, for a GPX track the SHA-256
    of the file it was read from."""

    key: int
    path: str | None = None
    size_bytes: int | None = None
    source_sha256: bytes | None = None


_PAGE = {
    VIDEO: text(
        'SELECT video_key AS key, path, size_bytes, NULL::bytea AS sha FROM library_videos '
        'WHERE project_id = :p AND trashed_at IS NOT NULL AND trashed_at <= :w '
        'ORDER BY trashed_at, video_key LIMIT :n'
    ),
    TRACK: text(
        'SELECT track_key AS key, NULL::text AS path, NULL::bigint AS size_bytes, '
        'source_sha256 AS sha FROM media_tracks '
        'WHERE project_id = :p AND video_key IS NULL AND trashed_at IS NOT NULL AND trashed_at <= :w '
        'ORDER BY trashed_at, track_key LIMIT :n'
    ),
}


async def chunk_page(
    session: AsyncSession, project: uuid.UUID, kind: str, watermark: dt.datetime, limit: int
) -> list[LockedMedia]:
    """The first trashed rows up to the watermark, oldest first (the partial index read backwards),
    not yet locked: erased rows are gone, so each chunk reads from the start."""
    rows = await session.execute(_PAGE[kind], {'p': project, 'w': watermark, 'n': limit})
    return [LockedMedia(int(r.key), r.path, r.size_bytes, r.sha) for r in rows]


_LOCK_VIDEOS = text(
    'SELECT video_key, path, size_bytes FROM library_videos WHERE project_id = :p '
    'AND video_key = ANY(:keys) AND trashed_at IS NOT NULL AND trashed_at <= :w '
    'ORDER BY video_key FOR UPDATE'
).bindparams(bindparam('keys', type_=_KEYS))
_LOCK_TRACKS = text(
    'SELECT track_key, source_sha256 FROM media_tracks WHERE project_id = :p '
    'AND track_key = ANY(:keys) AND video_key IS NULL AND trashed_at IS NOT NULL AND trashed_at <= :w '
    'ORDER BY track_key FOR UPDATE'
).bindparams(bindparam('keys', type_=_KEYS))


async def lock_videos_for_erase(
    session: AsyncSession, project: uuid.UUID, keys: Sequence[int], watermark: dt.datetime
) -> list[LockedMedia]:
    """Rank 8 of the lock order: the videos still trashed at the watermark, ``FOR UPDATE`` in key
    order. The check follows the lock, so a restore that committed first keeps its row."""
    rows = await session.execute(
        _LOCK_VIDEOS, {'p': project, 'keys': sorted(set(keys)), 'w': watermark}
    )
    return [LockedMedia(r.video_key, r.path, r.size_bytes) for r in rows]


async def lock_tracks_for_erase(
    session: AsyncSession, project: uuid.UUID, keys: Sequence[int], watermark: dt.datetime
) -> list[LockedMedia]:
    """Rank 9: the GPX tracks still trashed at the watermark, ``FOR UPDATE`` in key order."""
    rows = await session.execute(
        _LOCK_TRACKS, {'p': project, 'keys': sorted(set(keys)), 'w': watermark}
    )
    return [
        LockedMedia(r.track_key, None, None, bytes(r.source_sha256) if r.source_sha256 else None)
        for r in rows
    ]


_VIDEO_TRACKS = text(
    'SELECT COALESCE(sum(n_points), 0) FROM media_tracks WHERE video_key = ANY(:keys)'
).bindparams(bindparam('keys', type_=_KEYS))
_DELETE = {
    kind: text(
        f'DELETE FROM {_TABLE[kind][0]} WHERE project_id = :p AND {_TABLE[kind][1]} = ANY(:keys)'  # nosec B608  fixed names
    ).bindparams(bindparam('keys', type_=_KEYS))
    for kind in MEDIA_KINDS
}
_TRACK_POINTS = text(
    'SELECT COALESCE(sum(n_points), 0) FROM media_tracks WHERE track_key = ANY(:keys)'
).bindparams(bindparam('keys', type_=_KEYS))


async def embedded_points(session: AsyncSession, video_keys: Sequence[int]) -> int:
    """The points of these videos' embedded tracks (``ix_media_tracks_video``), read before the delete.
    The tracks themselves are not counted: they go with their video and are not what the dialog names."""
    return int(
        (await session.execute(_VIDEO_TRACKS, {'keys': sorted(set(video_keys))})).scalar_one()
    )


async def track_points_of(session: AsyncSession, track_keys: Sequence[int]) -> int:
    """The points of these tracks (the stored counts)."""
    return int(
        (await session.execute(_TRACK_POINTS, {'keys': sorted(set(track_keys))})).scalar_one()
    )


async def delete_rows(
    session: AsyncSession, project: uuid.UUID, kind: str, keys: Sequence[int]
) -> int:
    """The root delete of the chunk's locked rows; the points, embedded tracks and playable rows
    follow by ``ON DELETE CASCADE``."""
    result = await session.execute(_DELETE[kind], {'p': project, 'keys': sorted(set(keys))})
    return int(result.rowcount)  # type: ignore[attr-defined]  # a DML result
