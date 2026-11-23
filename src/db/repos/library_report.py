"""The reads behind the library's metadata report.

Each is one grouped statement over a project's rows, so its cost is the rows scanned, never one
statement per camera. The report job runs them in one ``project_tx`` under a statement timeout; no
request reads them. Every function takes a session inside ``project_tx``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import text


if TYPE_CHECKING:
    import datetime as dt
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


REPORT_TIMEOUT = '120s'

# one pass over photo_capture of the project (the project's primary-key range)
_PHOTO_GROUPS = text(
    """SELECT camera_make, camera_model, camera_serial, time_source, offset_minutes,
       count(*) AS n, min(taken_local) AS first_taken, max(taken_local) AS last_taken,
       count(*) FILTER (WHERE taken_local IS NULL) AS undated,
       count(*) FILTER (WHERE exif_status IN ('malformed', 'unknown')) AS unreadable
FROM photo_capture WHERE project_id = :p
GROUP BY camera_make, camera_model, camera_serial, time_source, offset_minutes"""
)
# the video capture the scan stored as JSON, one pass over the project's videos
_VIDEO_GROUPS = text(
    """SELECT capture->>'camera_make' AS camera_make, capture->>'camera_model' AS camera_model,
       capture->>'camera_serial' AS camera_serial, count(*) AS n
FROM library_videos WHERE project_id = :p AND trashed_at IS NULL
GROUP BY 1, 2, 3"""
)
_TRACKS = text(
    'SELECT count(*) FROM media_tracks t LEFT JOIN library_videos v ON v.video_key = t.video_key '
    'WHERE t.project_id = :p AND t.trashed_at IS NULL AND v.trashed_at IS NULL'
)
# ix_jobs_project_recent (project_id, kind, created_at DESC): the newest finished job of a kind
_NEWEST_DONE = text(
    """SELECT result FROM jobs
WHERE project_id = :p AND kind = :kind AND status = 'completed'
ORDER BY created_at DESC LIMIT 1"""
)


# the primary key of photo_capture, newest first
_NEWEST_CAPTURE = text('SELECT max(photo_key) FROM photo_capture WHERE project_id = :p')


@dataclass(frozen=True)
class PhotoGroup:
    make: str | None
    model: str | None
    serial: str | None
    time_source: str | None
    offset_minutes: int | None
    photos: int
    first_taken: dt.datetime | None
    last_taken: dt.datetime | None
    undated: int
    unreadable: int


@dataclass(frozen=True)
class VideoGroup:
    make: str | None
    model: str | None
    serial: str | None
    videos: int


async def set_report_timeout(session: AsyncSession) -> None:
    """Bound every statement of the transaction (``SET LOCAL``: it ends with it)."""
    await session.execute(text(f"SET LOCAL statement_timeout = '{REPORT_TIMEOUT}'"))  # nosec B608  constant


async def photo_groups(session: AsyncSession, project: uuid.UUID) -> list[PhotoGroup]:
    rows = await session.execute(_PHOTO_GROUPS, {'p': project})
    return [
        PhotoGroup(
            r.camera_make,
            r.camera_model,
            r.camera_serial,
            r.time_source,
            r.offset_minutes,
            r.n,
            r.first_taken,
            r.last_taken,
            r.undated,
            r.unreadable,
        )
        for r in rows
    ]


async def video_groups(session: AsyncSession, project: uuid.UUID) -> list[VideoGroup]:
    rows = await session.execute(_VIDEO_GROUPS, {'p': project})
    return [VideoGroup(r.camera_make, r.camera_model, r.camera_serial, r.n) for r in rows]


async def track_count(session: AsyncSession, project: uuid.UUID) -> int:
    return int((await session.execute(_TRACKS, {'p': project})).scalar_one())


async def newest_result(
    session: AsyncSession, project: uuid.UUID, kind: str
) -> dict[str, Any] | None:
    """The stored result of the project's newest completed job of ``kind``."""
    found = (await session.execute(_NEWEST_DONE, {'p': project, 'kind': kind})).first()
    return None if found is None else found.result


async def newest_capture_key(session: AsyncSession, project: uuid.UUID) -> int | None:
    """The largest ``photo_key`` that has a capture row (``None``: no photo read yet)."""
    found = (await session.execute(_NEWEST_CAPTURE, {'p': project})).scalar_one()
    return None if found is None else int(found)
