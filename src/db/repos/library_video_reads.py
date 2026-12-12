"""The reads behind a library video's detail, file and track routes, and the videos along a track.
Every function takes a session inside ``project_tx``; the list is paged by a served keyset cursor.

- a video by its image id: ``uq_photos_image_id`` (``project_id``, ``image_id``), then ``uq_library_videos_photo``
  and the photo's state by primary key (the content hashes of the photo row are the cache key of its poster url); a trashed video (its ``photo_state.trashed_at``) is not found. This is the
  one resolver of every video route: the locked-folder rule of chapter 13 is one more conjunct of
  :data:`_LIVE` (``NOT s.locked``);
- the stream facts of several videos by photo key (the memory render's clips): ``uq_library_videos_photo``, one set read;
- a video's embedded tracks: ``ix_media_tracks_video``;
- the GPX tracks covering a video's time, read only when it has no embedded track: ``ix_media_tracks_start``;
- the points of those tracks: ``ix_media_track_points_time`` (``track_key``, ``t_utc``);
- the videos along a track and their capped count: ``ix_library_videos_time``.
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING, Any

from sqlalchemy import text

from src.db.queries.keyset import SortKey, keyset_clause, order_terms, sort_spec
from src.db.queries.totals import scalar_in_budget
from src.domain.list_totals import COUNT_BUDGET_MS, TOTAL_CAP, Total
from src.domain.video_codec import FACT_COLUMNS, facts_of_row
from src.domain.video_track_time import (
    GPX_TRACK_LOOKBACK_S,
    VIDEO_ALONG_LOOKBACK_S,
    VIDEO_TRACK_MAX_POINTS,
)


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.video_codec import VideoFacts

ALONG_SORT = sort_spec(
    'library_track_videos',
    [SortKey('v.start_utc', 'timestamptz', 'asc')],
    tiebreak='v.video_key',
    tiebreak_kind='bigint',
)
COVERING_MAX = 5

_VIDEO = (
    'v.video_key, v.photo_key, ph.image_id, ph.source_identifier, v.path, v.source_state, v.size_bytes, v.duration_s, v.start_utc, '
    'v.end_utc, v.container, v.codec, v.codec_string, v.audio_codec, v.bit_depth, v.transfer, '
    "v.width, v.height, v.rotation_deg, v.start_offset_s, v.frame_rate, v.storyboard, v.capture ->> 'taken_local' AS taken_local, "
    'ph.content_sha256, ph.imohash, v.analysed_choice, v.analysed_stages, v.sample_every_s'
)
_FACTS = ', '.join(f'v.{name}' for name in FACT_COLUMNS)
_TRACK = 't.track_key, t.track_id, t.source_kind, t.file_name, t.n_points, t.policy_applied, t.start_utc, t.end_utc'


_LIVE = (
    'ph.project_id = :project AND ph.image_id = :image_id AND s.trashed_at IS NULL AND NOT s.locked'
)
"""A video a route may answer: this library's, not in the trash and not in the locked folder (chapter 13)."""


async def video_by_image_id(
    session: AsyncSession, project_id: uuid.UUID, image_id: uuid.UUID
) -> dict[str, Any] | None:
    """The video with the columns the detail, file and track routes need, or ``None``."""
    row = (
        await session.execute(
            text(
                f'SELECT {_VIDEO} FROM photos ph '  # nosec B608  fixed column list
                'JOIN photo_state s ON s.photo_key = ph.photo_key '
                'JOIN library_videos v ON v.photo_key = ph.photo_key '
                f'WHERE {_LIVE}'
            ),
            {'project': project_id, 'image_id': image_id},
        )
    ).first()
    return None if row is None else dict(row._mapping)


async def facts_by_photo_keys(
    session: AsyncSession, project_id: uuid.UUID, photo_keys: Sequence[int]
) -> dict[int, VideoFacts]:
    """The stream facts of this library's videos among ``photo_keys``, by photo key; a key that is no video of the
    library has no entry."""
    rows = (
        await session.execute(
            text(
                f'SELECT v.photo_key, {_FACTS} FROM library_videos v '  # nosec B608  fixed column list
                'WHERE v.project_id = :project AND v.photo_key = ANY(:keys)'
            ),
            {'project': project_id, 'keys': list(photo_keys)},
        )
    ).all()
    return {row.photo_key: facts_of_row(row._mapping) for row in rows}


async def storyboards_by_photo_keys(
    session: AsyncSession, project_id: uuid.UUID, photo_keys: Sequence[int]
) -> dict[int, Any]:
    """The recorded storyboard of each video among ``photo_keys`` that has one, by photo key (a video the job
    has not reached has no entry)."""
    rows = (
        await session.execute(
            text(
                'SELECT v.photo_key, v.storyboard FROM library_videos v '
                'WHERE v.project_id = :project AND v.photo_key = ANY(:keys) AND v.storyboard IS NOT NULL'
            ),
            {'project': project_id, 'keys': list(photo_keys)},
        )
    ).all()
    return {row.photo_key: row.storyboard for row in rows}


async def embedded_tracks(
    session: AsyncSession, project_id: uuid.UUID, video_key: int
) -> list[dict[str, Any]]:
    """The tracks read from the video itself, in time order."""
    rows = await session.execute(
        text(
            f'SELECT {_TRACK} FROM media_tracks t '  # nosec B608  fixed column list
            'WHERE t.project_id = :project AND t.video_key = :video_key AND t.trashed_at IS NULL '
            'ORDER BY t.start_utc, t.track_key'
        ),
        {'project': project_id, 'video_key': video_key},
    )
    return [dict(r._mapping) for r in rows]


async def covering_tracks(
    session: AsyncSession, project_id: uuid.UUID, *, start: dt.datetime, end: dt.datetime
) -> list[dict[str, Any]]:
    """At most :data:`COVERING_MAX` tracks of GPX files that run over ``[start, end]`` and started at most
    :data:`~src.domain.video_track_time.GPX_TRACK_LOOKBACK_S` before ``start``, newest first. The lower
    bound keeps the read to a week of tracks (``ix_media_tracks_start``)."""
    rows = await session.execute(
        text(
            f'SELECT {_TRACK} FROM media_tracks t '  # nosec B608  fixed column list
            "WHERE t.project_id = :project AND t.source_kind <> 'video_embedded' AND t.trashed_at IS NULL "
            'AND t.start_utc <= :end AND t.start_utc >= :earliest AND t.end_utc >= :start '
            'ORDER BY t.start_utc DESC, t.track_key DESC LIMIT :limit'
        ),
        {
            'project': project_id,
            'start': start,
            'end': end,
            'earliest': start - dt.timedelta(seconds=GPX_TRACK_LOOKBACK_S),
            'limit': COVERING_MAX,
        },
    )
    return [dict(r._mapping) for r in rows]


async def track_points(
    session: AsyncSession,
    *,
    track_keys: Sequence[int],
    last_seqs: Sequence[int],
    stride: int,
    time_from: dt.datetime,
    time_to: dt.datetime,
) -> list[dict[str, Any]]:
    """The points of ``track_keys`` in time order inside ``[time_from, time_to]``,
    every ``stride``-th by ``seq`` and the last of each track (``last_seqs``, aligned with the keys),
    at most the bound plus two a track."""
    rows = await session.execute(
        text(
            'SELECT track_key, seq, t_utc, lat, lon, alt_m, speed_mps, heading_deg, t_media_s '
            'FROM media_track_points WHERE track_key = ANY(:keys) '
            'AND t_utc BETWEEN :time_from AND :time_to '
            'AND (seq % :stride = 0 OR (track_key, seq) IN '
            '(SELECT * FROM unnest(CAST(:keys AS bigint[]), CAST(:last_seqs AS integer[])))) '
            'ORDER BY track_key, t_utc LIMIT :cap'
        ),
        {
            'keys': list(track_keys),
            'last_seqs': list(last_seqs),
            'stride': stride,
            'time_from': time_from,
            'time_to': time_to,
            'cap': VIDEO_TRACK_MAX_POINTS + 2 * len(track_keys),
        },
    )
    return [dict(r._mapping) for r in rows]


def _along_where(keyset_sql: str) -> str:
    return (
        'v.project_id = :project AND vs.trashed_at IS NULL AND v.start_utc >= :earliest '
        'AND v.start_utc <= :track_end '
        'AND v.end_utc >= :track_start' + (f' AND {keyset_sql}' if keyset_sql else '')
    )


def _along_params(
    project_id: uuid.UUID, track_start: dt.datetime, track_end: dt.datetime
) -> dict[str, Any]:
    return {
        'project': project_id,
        'track_start': track_start,
        'track_end': track_end,
        'earliest': track_start - dt.timedelta(seconds=VIDEO_ALONG_LOOKBACK_S),
    }


async def videos_along(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    track_start: dt.datetime,
    track_end: dt.datetime,
    after: Sequence[Any] | None,
    limit: int,
    view: Sequence[str] = (),
    view_params: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Up to ``limit`` videos running over the track's time that ``view`` (exclusion conjuncts over
    ``library_videos v``) keeps, by start time, after the cursor."""
    keyset = keyset_clause(ALONG_SORT, after)
    where = ' AND '.join([_along_where(keyset.sql), *view])
    rows = await session.execute(
        text(
            f'SELECT vp.image_id, vp.source_identifier, v.path, v.start_utc, v.duration_s, {ALONG_SORT.select_list()} '  # nosec B608  fixed column list and the sort's own text
            'FROM library_videos v JOIN photos vp ON vp.photo_key = v.photo_key '
            'JOIN photo_state vs ON vs.photo_key = v.photo_key '
            f'WHERE {where} '
            f'ORDER BY {order_terms(ALONG_SORT)} LIMIT :limit'
        ),
        {
            **(view_params or {}),
            **_along_params(project_id, track_start, track_end),
            'limit': limit,
            **keyset.params,
        },
    )
    return [dict(r._mapping) for r in rows]


async def videos_along_total(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    track_start: dt.datetime,
    track_end: dt.datetime,
    view: Sequence[str] = (),
    view_params: Mapping[str, Any] | None = None,
) -> Total:
    """The same videos counted to the cap inside the budget (``unknown`` when it ran over)."""
    where = ' AND '.join([_along_where(''), *view])
    statement = text(
        'SELECT count(*) FROM (SELECT 1 FROM library_videos v '  # nosec B608  fixed text
        'JOIN photo_state vs ON vs.photo_key = v.photo_key '
        f'WHERE {where} LIMIT :cap) c'
    )
    counted = await scalar_in_budget(
        session,
        statement,
        {
            **(view_params or {}),
            **_along_params(project_id, track_start, track_end),
            'cap': TOTAL_CAP + 1,
        },
        COUNT_BUDGET_MS,
    )
    return Total.not_counted() if counted is None else Total.of_count(int(counted), TOTAL_CAP)
