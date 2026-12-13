"""The statements of the library statistics: the figures the nightly job counts, and the one snapshot row.

Every function takes a session already inside the project's transaction (the job's ``ctx.session()`` or a
request's ``project_tx``). The job is the only caller of the counting statements; a request reads the snapshot
by its primary key. Each statement is a module constant so the plan test reads the very text the code sends.

* ``PHOTO_BYTES_SQL``: the stored originals' bytes by where they live, over ``ix_photos_project_photo``.
* ``FILE_ROLES_SQL``: the photos with a motion file and with a raw file, over ``ix_photo_files_project_id``.
* ``VIDEOS_SQL``: the videos not in the trash and their bytes: the videos' own index of ``photo_state``
  (``ix_photo_state_videos``) and each video's facts by one probe of ``uq_library_videos_photo`` (a video is a photo, chapter 14).
* ``SHOWN_VIDEOS_SQL``: the videos the timeline shows, over ``ix_photo_state_videos``: the part of the timeline's
  photo tally that is videos.
* ``ADDED_DAYS_SQL``: the photos (not the videos, which ``n_videos`` counts) added per day of the last 365 days, over ``ix_photos_created_brin``
  (https://www.postgresql.org/docs/18/brin.html) or the project index, whichever the planner prices lower.
* ``SNAPSHOT_SQL``: the row of the project, by the primary key of ``library_statistics``.
"""

from __future__ import annotations

import datetime as dt
import json
from typing import TYPE_CHECKING, Any, NamedTuple

from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import JSONB

from src.db.queries.library_filter import summary_buckets_sql
from src.domain.library_day import UTC_NAME
from src.domain.library_visibility import SHOWN, VISIBILITY_SQL
from src.domain.storage_keys import STORE_ROOT


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

HEATMAP_DAYS = 365
"""How many days back the photos-added-per-day read goes."""
UPLOADED_PREFIX = f'{STORE_ROOT}/'
"""A key under the store root is an original the product kept (an upload)."""
FOLDER_PREFIX = 'source/'
"""A key under a watched folder's root is an original read where it lies: ``source/<root name>/<path>``
(``photo_path_keys.file_key``), for ``source_root`` and every alias alike."""

PHOTO_BYTES_SQL = text(
    'SELECT COALESCE(sum(size_bytes) FILTER (WHERE storage_key LIKE :uploaded), 0)::bigint AS uploaded, '
    'COALESCE(sum(size_bytes) FILTER (WHERE storage_key LIKE :folders), 0)::bigint AS folders '
    "FROM photos WHERE project_id = :project AND media_kind = 'photo'"
)
FILE_ROLES_SQL = text(
    "SELECT count(DISTINCT photo_key) FILTER (WHERE role = 'motion')::bigint AS live, "
    "count(DISTINCT photo_key) FILTER (WHERE role = 'raw')::bigint AS raw_pairs "
    'FROM photo_files WHERE project_id = :project'
)
VIDEOS_SQL = text(
    'SELECT count(*)::bigint AS n, COALESCE(sum(v.size_bytes), 0)::bigint AS bytes '
    'FROM photo_state s JOIN LATERAL (SELECT size_bytes FROM library_videos '
    'WHERE photo_key = s.photo_key LIMIT 1) v ON true '
    "WHERE s.project_id = :project AND s.media_kind = 'video' AND s.trashed_at IS NULL"
)
# The facts of a video are one row by ``uq_library_videos_photo``; the LIMIT 1 says so to the planner, which
# does not flatten a lateral subquery that has one (https://www.postgresql.org/docs/18/sql-select.html, LATERAL).
# Without it the join is a merge or a hash of the whole of ``library_videos`` (every library's videos) against
# this library's, which grows with the deployment; with it each of the library's videos is one probe.
SHOWN_VIDEOS_SQL = text(
    'SELECT count(*)::bigint FROM photo_state '  # nosec B608  constant fragments
    f"WHERE project_id = :project AND media_kind = 'video' AND {VISIBILITY_SQL} = {SHOWN}"
)
ADDED_DAYS_SQL = text(
    'SELECT (created_at AT TIME ZONE :zone)::date AS day, count(*)::bigint AS photos '
    "FROM photos WHERE project_id = :project AND media_kind = 'photo' AND created_at >= :since "
    'GROUP BY day ORDER BY day'
)
SNAPSHOT_SQL = text('SELECT computed_at, body FROM library_statistics WHERE project_id = :project')
# upsert kept as written: computed_at moves on every write and the statement returns it
UPSERT_SQL = text(
    'INSERT INTO library_statistics (project_id, computed_at, body) VALUES (:project, now(), :body) '
    'ON CONFLICT (project_id) DO UPDATE SET computed_at = EXCLUDED.computed_at, body = EXCLUDED.body '
    'RETURNING computed_at'
).bindparams(bindparam('body', type_=JSONB))


class PhotoBytes(NamedTuple):
    uploaded: int
    folders: int


class FileRoles(NamedTuple):
    live: int
    raw_pairs: int


class VideoTotals(NamedTuple):
    n: int
    bytes: int


class Snapshot(NamedTuple):
    computed_at: dt.datetime
    body: dict[str, Any]


async def photo_bytes(session: AsyncSession, project: uuid.UUID) -> PhotoBytes:
    row = (
        await session.execute(
            PHOTO_BYTES_SQL,
            {
                'project': project,
                'uploaded': f'{UPLOADED_PREFIX}%',
                'folders': f'{FOLDER_PREFIX}%',
            },
        )
    ).one()
    return PhotoBytes(int(row.uploaded), int(row.folders))


async def file_roles(session: AsyncSession, project: uuid.UUID) -> FileRoles:
    row = (await session.execute(FILE_ROLES_SQL, {'project': project})).one()
    return FileRoles(int(row.live), int(row.raw_pairs))


async def video_totals(session: AsyncSession, project: uuid.UUID) -> VideoTotals:
    row = (await session.execute(VIDEOS_SQL, {'project': project})).one()
    return VideoTotals(int(row.n), int(row.bytes))


async def shown_video_count(session: AsyncSession, project: uuid.UUID) -> int:
    return int((await session.execute(SHOWN_VIDEOS_SQL, {'project': project})).scalar_one())


async def added_per_day(
    session: AsyncSession, project: uuid.UUID, now: dt.datetime, time_zone: str | None
) -> list[tuple[dt.date, int]]:
    """``(day, photos)`` of the days with a photo added in the last :data:`HEATMAP_DAYS` days, oldest first.
    A day is the library's own (``time_zone`` is the library setting, an IANA name; none is UTC)."""
    since = now - dt.timedelta(days=HEATMAP_DAYS)
    rows = await session.execute(
        ADDED_DAYS_SQL, {'project': project, 'since': since, 'zone': time_zone or UTC_NAME}
    )
    return [(r.day, int(r.photos)) for r in rows]


async def shown_photos_per_month(
    session: AsyncSession, project: uuid.UUID
) -> list[tuple[dt.date, int]]:
    """``(month, photos)`` of the shown photos from the timeline's own tallies (``sum_timeline_now``),
    the no-date bucket included: the very counts the timeline summary serves."""
    rows = await session.execute(
        text(summary_buckets_sql('vis')), {'sum_project': project, 'vis': [SHOWN]}
    )
    return [(r.bucket, int(r.n)) for r in rows]


async def read_snapshot(session: AsyncSession, project: uuid.UUID) -> Snapshot | None:
    row = (await session.execute(SNAPSHOT_SQL, {'project': project})).first()
    if row is None:
        return None
    body = json.loads(row.body) if isinstance(row.body, str) else row.body
    return Snapshot(row.computed_at, body)


async def write_snapshot(
    session: AsyncSession, project: uuid.UUID, body: dict[str, Any]
) -> dt.datetime:
    """Replace the project's snapshot; the time the database stamped on it."""
    stamped: dt.datetime = (
        await session.execute(UPSERT_SQL, {'project': project, 'body': body})
    ).scalar_one()
    return stamped
