"""GPS tracks (``media_tracks`` and ``media_track_points``): the writes of the scan and of a GPX
upload. Every function takes a session inside ``project_tx`` and never commits.

A track is one segment of a file: a video's embedded track or a GPX ``trkseg``. Its points are
numbered ``seq`` 0..n-1 in time order when they are stored, so ``n_points - 1`` is the last one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import delete, insert, select, tuple_, update

from src.db.models.library import MediaTrack, MediaTrackPoint
from src.db.repos.upserts import any_of
from src.db.rowcount import rows_affected


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

POINT_CHUNK = 3_600


@dataclass(frozen=True)
class NewTrack:
    """One segment's row. ``bbox`` is west, south, east, north."""

    source_kind: str
    video_key: int | None
    file_name: str
    device: str | None
    start_utc: dt.datetime
    end_utc: dt.datetime
    n_points: int
    bbox: tuple[float, float, float, float]
    simplified: dict[str, Any]
    policy_applied: str
    trashed_at: dt.datetime | None = None
    """Carried over when a re-read replaces a trashed GPX segment: no scan puts a track in the trash or back."""
    source_sha256: bytes | None = None
    """SHA-256 of the GPX file the row was read from (what an erase tombstones); none for an embedded track."""


@dataclass(frozen=True)
class NewPoint:
    t_utc: dt.datetime
    lat: float
    lon: float
    alt_m: float | None
    speed_mps: float | None
    heading_deg: float | None
    t_media_s: float | None


async def insert_tracks(
    session: AsyncSession,
    project_id: uuid.UUID,
    tracks: Sequence[tuple[NewTrack, Sequence[NewPoint]]],
) -> list[int]:
    """The rows and their points (``seq`` from 0, in the order given), in as few statements as the
    driver's batching allows (SQLAlchemy 2.1 "insertmanyvalues", ``sort_by_parameter_order`` so the
    keys come back in the order of ``tracks``); the keys of the rows."""
    if not tracks:
        return []
    keys = [
        int(key)
        for key in (
            await session.execute(
                insert(MediaTrack).returning(MediaTrack.track_key, sort_by_parameter_order=True),
                [_row_values(project_id, track) for track, _points in tracks],
            )
        ).scalars()
    ]
    await _insert_points(session, project_id, list(zip(keys, (p for _t, p in tracks), strict=True)))
    return keys


def _row_values(project_id: uuid.UUID, track: NewTrack) -> dict[str, Any]:
    west, south, east, north = track.bbox
    return {
        'project_id': project_id,
        'source_kind': track.source_kind,
        'video_key': track.video_key,
        'file_name': track.file_name,
        'device': track.device,
        'start_utc': track.start_utc,
        'end_utc': track.end_utc,
        'n_points': track.n_points,
        'min_lat': south,
        'min_lon': west,
        'max_lat': north,
        'max_lon': east,
        'simplified': track.simplified,
        'policy_applied': track.policy_applied,
        'trashed_at': track.trashed_at,
        'source_sha256': track.source_sha256,
    }


async def _insert_points(
    session: AsyncSession,
    project_id: uuid.UUID,
    tracks: Sequence[tuple[int, Sequence[NewPoint]]],
) -> None:
    """The points of each ``(track_key, points)``, numbered from 0, :data:`POINT_CHUNK` rows a statement
    across all the tracks."""
    rows = [
        {
            'track_key': track_key,
            'project_id': project_id,
            'seq': seq,
            't_utc': p.t_utc,
            'lat': p.lat,
            'lon': p.lon,
            'alt_m': p.alt_m,
            'speed_mps': p.speed_mps,
            'heading_deg': p.heading_deg,
            't_media_s': p.t_media_s,
        }
        for track_key, points in tracks
        for seq, p in enumerate(points)
    ]
    for start in range(0, len(rows), POINT_CHUNK):
        await session.execute(insert(MediaTrackPoint), rows[start : start + POINT_CHUNK])


async def delete_file_segments(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    source_kind: str,
    file_name: str,
    start_utcs: Sequence[dt.datetime],
) -> dict[dt.datetime, dt.datetime]:
    """The rows of earlier reads of the same GPX file (a segment is the same one when its file name and
    start are), so a second scan of a file replaces its segments instead of doubling them. Points
    go with their row. Returns ``{start_utc: trashed_at}`` of the removed rows that were in the trash,
    which the caller writes back: a re-read keeps the person's trash decision."""
    result = await session.execute(
        delete(MediaTrack)
        .where(
            MediaTrack.project_id == project_id,
            MediaTrack.source_kind == source_kind,
            MediaTrack.file_name == file_name,
            any_of(MediaTrack.start_utc, start_utcs),
        )
        .returning(MediaTrack.start_utc, MediaTrack.trashed_at)
    )
    return {r.start_utc: r.trashed_at for r in result if r.trashed_at is not None}


async def delete_all_tracks(session: AsyncSession, project_id: uuid.UUID) -> int:
    """Every track of the project (their points go with them): the policy ``drop`` keeps none."""
    result = await session.execute(delete(MediaTrack).where(MediaTrack.project_id == project_id))
    return rows_affected(result)


async def tracks_to_coarsen(
    session: AsyncSession,
    project_id: uuid.UUID,
    after: tuple[dt.datetime, int] | None,
    limit: int,
) -> list[tuple[int, dt.datetime]]:
    """The next tracks stored in full (``policy_applied = 'store'``) as ``(track_key, start_utc)``,
    newest first after ``after``: ``ix_media_tracks_start`` in its own order."""
    statement = select(MediaTrack.track_key, MediaTrack.start_utc).where(
        MediaTrack.project_id == project_id, MediaTrack.policy_applied == 'store'
    )
    if after is not None:
        statement = statement.where(
            tuple_(MediaTrack.start_utc, MediaTrack.track_key) < tuple_(*after)
        )
    rows = await session.execute(
        statement.order_by(MediaTrack.start_utc.desc(), MediaTrack.track_key.desc()).limit(limit)
    )
    return [(r.track_key, r.start_utc) for r in rows]


async def points_of(session: AsyncSession, track_key: int) -> list[NewPoint]:
    """A track's points in time order (the primary key ``(track_key, seq)``)."""
    rows = await session.execute(
        select(
            MediaTrackPoint.t_utc,
            MediaTrackPoint.lat,
            MediaTrackPoint.lon,
            MediaTrackPoint.alt_m,
            MediaTrackPoint.speed_mps,
            MediaTrackPoint.heading_deg,
            MediaTrackPoint.t_media_s,
        )
        .where(MediaTrackPoint.track_key == track_key)
        .order_by(MediaTrackPoint.seq)
    )
    return [NewPoint(*r) for r in rows]


async def replace_points(
    session: AsyncSession,
    project_id: uuid.UUID,
    track_key: int,
    track: NewTrack,
    points: Sequence[NewPoint],
) -> None:
    """Swap a track's points for ``points`` (numbered from 0) and its row's span, count, box and line
    for the new ones, in the caller's transaction."""
    west, south, east, north = track.bbox
    await session.execute(delete(MediaTrackPoint).where(MediaTrackPoint.track_key == track_key))
    await _insert_points(session, project_id, [(track_key, points)])
    await session.execute(
        update(MediaTrack)
        .where(MediaTrack.track_key == track_key)
        .values(
            start_utc=track.start_utc,
            end_utc=track.end_utc,
            n_points=track.n_points,
            min_lat=south,
            min_lon=west,
            max_lat=north,
            max_lon=east,
            simplified=track.simplified,
            policy_applied=track.policy_applied,
        )
    )


async def delete_tracks(session: AsyncSession, track_keys: Sequence[int]) -> None:
    """Tracks that keep no point under a policy (the primary key)."""
    if track_keys:
        await session.execute(delete(MediaTrack).where(any_of(MediaTrack.track_key, track_keys)))
