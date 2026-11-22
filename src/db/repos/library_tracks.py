"""GPS tracks (``media_tracks`` and ``media_track_points``): the writes of the scan and of a GPX
upload. Every function takes a session inside ``project_tx`` and never commits.

A track is one segment of a file: a video's embedded track or a GPX ``trkseg``. Its points are
numbered ``seq`` 0..n-1 in time order when they are stored, so ``n_points - 1`` is the last one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import delete, insert

from src.db.models.library import MediaTrack, MediaTrackPoint
from src.db.repos.upserts import any_of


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


@dataclass(frozen=True)
class NewPoint:
    t_utc: dt.datetime
    lat: float
    lon: float
    alt_m: float | None
    speed_mps: float | None
    heading_deg: float | None
    t_media_s: float | None


async def insert_track(
    session: AsyncSession,
    project_id: uuid.UUID,
    track: NewTrack,
    points: Sequence[NewPoint],
) -> int:
    """The row and its points (``seq`` from 0, in the order given); the key of the row."""
    west, south, east, north = track.bbox
    track_key = (
        await session.execute(
            insert(MediaTrack)
            .values(
                project_id=project_id,
                source_kind=track.source_kind,
                video_key=track.video_key,
                file_name=track.file_name,
                device=track.device,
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
            .returning(MediaTrack.track_key)
        )
    ).scalar_one()
    for start in range(0, len(points), POINT_CHUNK):
        await session.execute(
            insert(MediaTrackPoint),
            [
                {
                    'track_key': track_key,
                    'project_id': project_id,
                    'seq': start + offset,
                    't_utc': p.t_utc,
                    'lat': p.lat,
                    'lon': p.lon,
                    'alt_m': p.alt_m,
                    'speed_mps': p.speed_mps,
                    'heading_deg': p.heading_deg,
                    't_media_s': p.t_media_s,
                }
                for offset, p in enumerate(points[start : start + POINT_CHUNK])
            ],
        )
    return int(track_key)


async def delete_file_segments(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    source_kind: str,
    file_name: str,
    start_utcs: Sequence[dt.datetime],
) -> int:
    """The rows of earlier reads of the same GPX file (a segment is the same one when its file name and
    start are), so a second scan of a file replaces its segments instead of doubling them. Points
    go with their row. Returns the rows removed."""
    result = await session.execute(
        delete(MediaTrack).where(
            MediaTrack.project_id == project_id,
            MediaTrack.source_kind == source_kind,
            MediaTrack.file_name == file_name,
            any_of(MediaTrack.start_utc, start_utcs),
        )
    )
    return int(result.rowcount)  # type: ignore[attr-defined]
