"""The reads behind the library's track and video routes. Every function takes a session inside
``project_tx``; a list is paged by a served keyset cursor, never by ``OFFSET``.

- the track list and the library map's lines: ``ix_media_tracks_start`` (``project_id``, ``start_utc DESC``,
  ``track_key DESC``);
- the tracks of the library map (count and box): the project prefix of ``ix_media_tracks_start`` and the trashed videos by their photo state;
- a track by its wire id: ``uq_media_tracks_track_id``; its video by the primary key of ``library_videos``;
- a page of points: the primary key ``(track_key, seq)``;
- the photos along a track: the GiST index ``ix_photo_state_location`` inside the track's box, then the
  time filter, one statement;
- the video list: ``ix_library_videos_recent`` (``project_id``, ``video_key DESC``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy import text

from src.db.queries.keyset import SortKey, keyset_clause, order_terms, sort_spec
from src.db.queries.totals import scalar_in_budget
from src.domain.list_totals import COUNT_BUDGET_MS, TOTAL_CAP, Total


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.geo_box import GeoBox

TRACK_SORT = sort_spec(
    'library_tracks',
    [SortKey('t.start_utc', 'timestamptz', 'desc')],
    tiebreak='t.track_key',
    tiebreak_kind='bigint',
)
VIDEO_SORT = sort_spec(
    'library_videos', [], tiebreak='v.video_key', tiebreak_kind='bigint', direction='desc'
)
PHOTOS_ALONG_MAX = 200

_JOIN_VIDEO = (
    'LEFT JOIN library_videos v ON v.video_key = t.video_key '
    'LEFT JOIN photos vp ON vp.photo_key = v.photo_key '
    'LEFT JOIN photo_state vs ON vs.photo_key = v.photo_key '
)
VISIBLE = 't.trashed_at IS NULL AND vs.trashed_at IS NULL'
"""A track is shown when it is not in the trash and, for an embedded one, neither is its video (the trash
of a video is its photo's: ``photo_state.trashed_at``)."""

_CARD = (
    't.track_key, t.track_id, t.source_kind, t.device, t.file_name, t.start_utc, t.end_utc, '
    't.n_points, t.min_lon, t.min_lat, t.max_lon, t.max_lat, vp.image_id'
)


def _track_filter(
    time_from: dt.datetime | None, time_to: dt.datetime | None
) -> tuple[str, dict[str, Any]]:
    parts, params = [], {}
    if time_from is not None:
        parts.append('AND t.end_utc >= :time_from')
        params['time_from'] = time_from
    if time_to is not None:
        parts.append('AND t.start_utc <= :time_to')
        params['time_to'] = time_to
    return ' '.join(parts), params


async def track_total(
    session: AsyncSession,
    project_id: uuid.UUID,
    time_from: dt.datetime | None,
    time_to: dt.datetime | None,
    view: Sequence[str] = (),
    view_params: Mapping[str, Any] | None = None,
) -> Total:
    """The tracks in range ``view`` keeps, counted to the cap inside the budget (``unknown`` when it
    ran over)."""
    where, params = _track_filter(time_from, time_to)
    statement = text(
        f'SELECT count(*) FROM (SELECT 1 FROM media_tracks t {_JOIN_VIDEO}'  # nosec B608  fixed column lists, the sort's own text and bound parameters
        f'WHERE t.project_id = :project AND {VISIBLE} {where}{_and_view(view)} LIMIT :cap) c'
    )
    counted = await scalar_in_budget(
        session,
        statement,
        {**(view_params or {}), 'project': project_id, 'cap': TOTAL_CAP + 1, **params},
        COUNT_BUDGET_MS,
    )
    return Total.not_counted() if counted is None else Total.of_count(int(counted), TOTAL_CAP)


def tracks_page_sql(where: str, keyset_sql: str, view: Sequence[str] = ()) -> str:
    """The statement of one page of track cards: ``where`` the range test, ``keyset_sql`` the
    cursor's, ``view`` the exclusion conjuncts (a hidden place probes ``ix_geo_places_point`` once
    per track)."""
    return (
        f'SELECT {_CARD}, {TRACK_SORT.select_list()} FROM media_tracks t '  # nosec B608  fixed column lists, the sort's own text and bound parameters
        f'{_JOIN_VIDEO}'
        f'WHERE t.project_id = :project AND {VISIBLE} {where}{_and_view(view)} '
        f'{"AND " + keyset_sql if keyset_sql else ""} '
        f'ORDER BY {order_terms(TRACK_SORT)} LIMIT :limit'
    )


LOCATED_TRACKS = (
    'SELECT count(*) AS n_tracks, min(t.min_lon) AS w, min(t.min_lat) AS so, '
    'max(t.max_lon) AS e, max(t.max_lat) AS n FROM media_tracks t '
    'WHERE t.project_id = :project AND t.trashed_at IS NULL '
    'AND NOT EXISTS (SELECT 1 FROM photo_state s '
    'JOIN LATERAL (SELECT v.video_key FROM library_videos v WHERE v.photo_key = s.photo_key LIMIT 1) v ON true '
    'WHERE s.project_id = :project AND s.trashed_at IS NOT NULL AND v.video_key = t.video_key)'
)
"""The same visibility as :data:`VISIBLE`, written as an anti-join on the trashed videos only: the library's
trashed photos (a small share, ``ix_photo_state_trashed``) each probe their video's facts by
``uq_library_videos_photo``. The LIMIT 1 says the probe is one row to the planner, which does not flatten a
lateral subquery that has one; without it the join reads the whole of ``library_videos`` in sequence to match
the trashed ones."""


async def located_tracks(
    session: AsyncSession, project_id: uuid.UUID
) -> tuple[int, tuple[float, float, float, float] | None]:
    """``(visible tracks, (west, south, east, north) around all of them or None)``: the library map's
    share of the video and GPX tracks. A track row always holds points (its box is not null), and
    ``drop`` stores no row, so every row counts as located."""
    row = (await session.execute(text(LOCATED_TRACKS), {'project': project_id})).one()
    extent = None if row.w is None else (row.w, row.so, row.e, row.n)
    return int(row.n_tracks), extent


async def tracks_page(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    time_from: dt.datetime | None,
    time_to: dt.datetime | None,
    after: Sequence[Any] | None,
    limit: int,
    view: Sequence[str] = (),
    view_params: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Up to ``limit`` track cards ``view`` keeps after the cursor, newest first, with the keys a
    cursor is made of."""
    where, params = _track_filter(time_from, time_to)
    keyset = keyset_clause(TRACK_SORT, after)
    rows = await session.execute(
        text(tracks_page_sql(where, keyset.sql, view)),
        {
            **(view_params or {}),
            'project': project_id,
            'limit': limit,
            **params,
            **keyset.params,
        },
    )
    return [dict(r._mapping) for r in rows]


def _meets_box(box: GeoBox | None) -> tuple[str, dict[str, Any]]:
    """The test that a track's box meets the viewport (a box with ``west > east`` crosses the antimeridian)."""
    if box is None:
        return '', {}
    longitude = (
        't.max_lon >= :west AND t.min_lon <= :east'
        if box.west <= box.east
        else '(t.max_lon >= :west OR t.min_lon <= :east)'
    )
    return (
        f' AND {longitude} AND t.max_lat >= :south AND t.min_lat <= :north',
        {'west': box.west, 'south': box.south, 'east': box.east, 'north': box.north},
    )


async def map_routes(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    time_from: dt.datetime | None,
    time_to: dt.datetime | None,
    box: GeoBox | None,
    limit: int,
    view: Sequence[str] = (),
    view_params: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Up to ``limit`` visible tracks, newest first, with their stored simplified line, that run in range
    and whose box meets ``box``: one statement, no query per track."""
    where, params = _track_filter(time_from, time_to)
    meets, box_params = _meets_box(box)
    rows = await session.execute(
        text(
            f'SELECT {_CARD}, t.simplified FROM media_tracks t {_JOIN_VIDEO}'  # nosec B608  fixed column lists and bound parameters
            f'WHERE t.project_id = :project AND {VISIBLE} {where}{meets}{_and_view(view)} '
            'ORDER BY t.start_utc DESC, t.track_key DESC LIMIT :limit'
        ),
        {**(view_params or {}), 'project': project_id, 'limit': limit, **params, **box_params},
    )
    return [dict(r._mapping) for r in rows]


async def track_by_id(
    session: AsyncSession,
    project_id: uuid.UUID,
    track_id: uuid.UUID,
    view: Sequence[str] = (),
    view_params: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """The card of one track ``view`` keeps (``uq_media_tracks_track_id``), or ``None``."""
    row = (
        await session.execute(
            text(
                f'SELECT {_CARD}, t.simplified FROM media_tracks t '  # nosec B608  fixed column lists, the sort's own text and bound parameters
                f'{_JOIN_VIDEO}'
                f'WHERE t.project_id = :project AND t.track_id = :track_id AND {VISIBLE}{_and_view(view)}'
            ),
            {**(view_params or {}), 'project': project_id, 'track_id': track_id},
        )
    ).first()
    return None if row is None else dict(row._mapping)


async def cards_by_keys(
    session: AsyncSession, project_id: uuid.UUID, track_keys: Sequence[int]
) -> list[dict[str, Any]]:
    """The cards of tracks just stored (the primary key), newest first."""
    if not track_keys:
        return []
    rows = await session.execute(
        text(
            f'SELECT {_CARD} FROM media_tracks t {_JOIN_VIDEO}'  # nosec B608  fixed column lists, the sort's own text and bound parameters
            f'WHERE t.project_id = :project AND t.track_key = ANY(:keys) AND {VISIBLE} '
            'ORDER BY t.start_utc DESC, t.track_key DESC'
        ),
        {'project': project_id, 'keys': list(track_keys)},
    )
    return [dict(r._mapping) for r in rows]


async def points_page(
    session: AsyncSession, track_key: int, *, after_seq: int, limit: int
) -> list[dict[str, Any]]:
    """The points after ``after_seq`` in time order (the primary key), at most ``limit``."""
    rows = await session.execute(
        text(
            'SELECT seq, t_utc, lat, lon, alt_m, speed_mps FROM media_track_points '
            'WHERE track_key = :track_key AND seq > :after ORDER BY seq LIMIT :limit'
        ),
        {'track_key': track_key, 'after': after_seq, 'limit': limit},
    )
    return [dict(r._mapping) for r in rows]


async def photos_along(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    box: tuple[float, float, float, float],
    start_utc: dt.datetime,
    end_utc: dt.datetime,
    view: Sequence[str] = (),
    view_params: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """The visible photos inside a track's box (``ix_photo_state_location``, the GiST index, read for the
    bound project by ``op_state_photos_in_box``: ``<@`` is not leakproof) and time span that ``view`` keeps (the conjuncts of the exclusion rules over ``photo_state s``), oldest
    first, at most :data:`PHOTOS_ALONG_MAX`."""
    west, south, east, north = box
    kept = ''.join(f' AND {w}' for w in view)
    rows = await session.execute(
        text(
            'SELECT p.photo_key, p.image_id, p.content_sha256, p.imohash, p.media_kind, s.taken_utc, s.lat, s.lon '  # nosec B608  constant fragments; values are bound
            'FROM photo_state s '
            'JOIN photos p ON p.photo_key = s.photo_key '
            'WHERE s.project_id = :project AND s.lat IS NOT NULL AND s.photo_key IN '
            '(SELECT public.op_state_photos_in_box(box(point(:west, :south), point(:east, :north)))) '
            'AND s.taken_utc BETWEEN :start AND :end '
            f'AND s.trashed_at IS NULL AND NOT s.hidden AND NOT s.archived{kept} '
            'ORDER BY s.taken_utc, s.photo_key LIMIT :limit'
        ),
        {
            **(view_params or {}),
            'project': project_id,
            'west': west,
            'south': south,
            'east': east,
            'north': north,
            'start': start_utc.replace(tzinfo=None),
            'end': end_utc.replace(tzinfo=None),
            'limit': PHOTOS_ALONG_MAX,
        },
    )
    return [dict(r._mapping) for r in rows]


def _and_view(view: Sequence[str]) -> str:
    """`` AND`` the exclusion conjuncts over ``library_videos v`` (a video list) or over
    ``media_tracks t`` with its ``library_videos v`` (a track read); empty: none."""
    return ''.join(f' AND {w}' for w in view)


async def video_total(
    session: AsyncSession,
    project_id: uuid.UUID,
    view: Sequence[str] = (),
    view_params: Mapping[str, Any] | None = None,
) -> Total:
    """The videos ``view`` keeps, counted to the cap inside the budget."""
    statement = text(
        'SELECT count(*) FROM (SELECT 1 FROM library_videos v '  # nosec B608  constant fragments; values are bound
        'JOIN photo_state vs ON vs.photo_key = v.photo_key '
        f'WHERE v.project_id = :project AND vs.trashed_at IS NULL{_and_view(view)} LIMIT :cap) c'
    )
    counted = await scalar_in_budget(
        session,
        statement,
        {**(view_params or {}), 'project': project_id, 'cap': TOTAL_CAP + 1},
        COUNT_BUDGET_MS,
    )
    return Total.not_counted() if counted is None else Total.of_count(int(counted), TOTAL_CAP)


async def videos_page(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    after: Sequence[Any] | None,
    limit: int,
    view: Sequence[str] = (),
    view_params: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Up to ``limit`` videos ``view`` keeps after the cursor, newest scan first (the columns a row of
    the list shows)."""
    keyset = keyset_clause(VIDEO_SORT, after)
    rows = await session.execute(
        text(
            f"SELECT vp.image_id, v.path, v.capture ->> 'taken_local' AS taken_local, v.duration_s, "  # nosec B608  fixed column lists, the sort's own text and bound parameters
            f'v.codec, v.has_track, {VIDEO_SORT.select_list()} FROM library_videos v '
            'JOIN photos vp ON vp.photo_key = v.photo_key '
            'JOIN photo_state vs ON vs.photo_key = v.photo_key '
            f'WHERE v.project_id = :project AND vs.trashed_at IS NULL{_and_view(view)} '
            f'{"AND " + keyset.sql if keyset.sql else ""} '
            f'ORDER BY {order_terms(VIDEO_SORT)} LIMIT :limit'
        ),
        {**(view_params or {}), 'project': project_id, 'limit': limit, **keyset.params},
    )
    return [dict(r._mapping) for r in rows]
