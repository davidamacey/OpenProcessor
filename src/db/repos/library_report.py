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
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


REPORT_TIMEOUT = '120s'

_PHOTO_COLUMNS = """SELECT c.camera_make, c.camera_model, c.camera_serial, c.time_source,
       c.offset_minutes, count(*) AS n, min(c.taken_local) AS first_taken,
       max(c.taken_local) AS last_taken,
       count(*) FILTER (WHERE c.taken_local IS NULL) AS undated,
       count(*) FILTER (WHERE c.exif_status IN ('malformed', 'unknown')) AS unreadable,
       count(*) FILTER (WHERE c.lat IS NOT NULL) AS located
FROM photo_capture c"""
_PHOTO_GROUP_BY = (
    ' GROUP BY c.camera_make, c.camera_model, c.camera_serial, c.time_source, c.offset_minutes'
)
_VIDEO_COLUMNS = """SELECT v.capture->>'camera_make' AS camera_make,
       v.capture->>'camera_model' AS camera_model,
       v.capture->>'camera_serial' AS camera_serial, count(*) AS n
FROM library_videos v JOIN photo_state vs ON vs.photo_key = v.photo_key
WHERE v.project_id = :p AND vs.trashed_at IS NULL"""
_TRACKS = text(
    'SELECT count(*) FROM media_tracks t LEFT JOIN library_videos v ON v.video_key = t.video_key '
    'LEFT JOIN photo_state vs ON vs.photo_key = v.photo_key '
    'WHERE t.project_id = :p AND t.trashed_at IS NULL AND vs.trashed_at IS NULL'
)
# ix_jobs_project_recent (project_id, kind, created_at DESC): the newest finished job of a kind
_NEWEST_DONE = text(
    """SELECT result FROM jobs
WHERE project_id = :p AND kind = :kind AND status = 'completed'
ORDER BY created_at DESC LIMIT 1"""
)


# the newest capture of the project: one probe of ``ix_photo_capture_project_key`` (project, photo key)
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
    located: int = 0


@dataclass(frozen=True)
class VideoGroup:
    make: str | None
    model: str | None
    serial: str | None
    videos: int


async def set_report_timeout(session: AsyncSession) -> None:
    """Bound every statement of the transaction (``SET LOCAL``: it ends with it)."""
    await session.execute(text(f"SET LOCAL statement_timeout = '{REPORT_TIMEOUT}'"))  # nosec B608  constant


def _anded(view: Sequence[str]) -> str:
    return ''.join(f' AND {w}' for w in view)


async def photo_groups(
    session: AsyncSession,
    project: uuid.UUID,
    view: Sequence[str] = (),
    view_params: Mapping[str, Any] | None = None,
) -> list[PhotoGroup]:
    """The project's capture rows grouped by camera, time source and offset: one pass over the
    project's ``photo_capture`` rows (read through ``ix_photo_capture_project_key``), and while ``view`` holds the conjuncts
    of the exclusion rules over ``photo_state s``, only the photos they keep (``photo_state``
    primary key per row)."""
    if view:
        where = f' JOIN photo_state s ON s.photo_key = c.photo_key WHERE c.project_id = :p{_anded(view)}'
    else:
        where = ' WHERE c.project_id = :p'
    statement = text(_PHOTO_COLUMNS + where + _PHOTO_GROUP_BY)  # nosec B608  constant fragments; values are bound
    rows = await session.execute(statement, {**(view_params or {}), 'p': project})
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
            r.located,
        )
        for r in rows
    ]


async def video_groups(
    session: AsyncSession,
    project: uuid.UUID,
    view: Sequence[str] = (),
    view_params: Mapping[str, Any] | None = None,
) -> list[VideoGroup]:
    """The project's videos grouped by camera (the capture the scan stored as JSON), one pass over
    them, only those ``view`` keeps (the photo rules over the video's photo key, ``ViewFilter.on``: a video is
    covered by the photo rules). A video in the trash is not counted (its photo's
    ``trashed_at``)."""
    statement = text(_VIDEO_COLUMNS + _anded(view) + ' GROUP BY 1, 2, 3')  # nosec B608  constant fragments; values are bound
    rows = await session.execute(statement, {**(view_params or {}), 'p': project})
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
