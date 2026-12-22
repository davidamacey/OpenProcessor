"""The reads and writes of the video follow-up pass's first step: the time and place of a video's object tracks.

- the work list: analysed videos in key order that have no ``video_track_places`` ledger row, one of another analyser
  or one that is not ``done``, walked on ``ix_library_videos_recent`` (``project_id``, ``video_key``) with the ledger's
  primary key probed per video;
- one video's clock facts, read ``FOR SHARE`` on ``uq_library_videos_photo`` so a re-analysis (whose first window
  updates that row) waits for the step's transaction or is seen as it is: a video whose analysis was rewound is not
  placed, and the ledger row this step writes can never outlive the tracks it describes;
- one video's tracks by the primary key ``(photo_key, track_no)``;
- the write: one ``UPDATE ... FROM unnest`` by that key, touching only rows whose values differ;
- the location purge's limit on the positions already written, one ``UPDATE`` over a page of videos by the primary
  key: none, or rounded.

Every function takes a session inside ``project_tx``; every statement is bounded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import ARRAY, REAL, BigInteger, DateTime, Integer, bindparam, text
from sqlalchemy.dialects.postgresql import DOUBLE_PRECISION

from src.db.repos.analysers import VIDEO_PLACES_KIND
from src.domain.location_policy import COARSE_DECIMALS, serves_places, serves_towns
from src.domain.track_place import TrackSpan


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.track_place import TrackPlace

KIND: Final = VIDEO_PLACES_KIND
"""The ledger kind of this step."""
TRACKS_MAX: Final = 20_000
"""The most tracks one video's step reads; a video has far fewer."""


@dataclass(frozen=True)
class WaitingVideo:
    video_key: int
    photo_key: int


@dataclass(frozen=True)
class VideoClock:
    """What places a video's tracks in time: its start on the clock (``None``: no clock), its end and its length."""

    video_key: int
    start_utc: dt.datetime | None
    end_utc: dt.datetime | None
    duration_s: float | None


_WAITING = text(
    'SELECT v.video_key, v.photo_key FROM library_videos v '
    'LEFT JOIN analysis_ledger l ON l.photo_key = v.photo_key AND l.kind = :kind '
    'WHERE v.project_id = :project AND v.video_key > :after AND v.analysed_at IS NOT NULL '
    "AND (l.photo_key IS NULL OR l.analyser_id <> :analyser OR l.state <> 'done') "
    'ORDER BY v.video_key LIMIT :n'
)


async def videos_needing_places(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    analyser_id: int,
    after_video_key: int = 0,
    limit: int,
) -> list[WaitingVideo]:
    """The next page of analysed videos whose tracks are not placed by ``analyser_id`` yet, in key order after
    ``after_video_key``. A video with no object track is on the list too: its ledger row is how it is settled."""
    rows = await session.execute(
        _WAITING,
        {
            'kind': KIND,
            'project': project_id,
            'after': after_video_key,
            'analyser': analyser_id,
            'n': limit,
        },
    )
    return [WaitingVideo(r.video_key, r.photo_key) for r in rows]


_CLOCK = text(
    'SELECT video_key, start_utc, end_utc, duration_s FROM library_videos '
    'WHERE photo_key = :photo AND project_id = :project AND analysed_at IS NOT NULL FOR SHARE'
)


async def lock_analysed_video(
    session: AsyncSession, project_id: uuid.UUID, photo_key: int
) -> VideoClock | None:
    """The clock facts of an analysed video, its row locked ``FOR SHARE`` until the transaction ends; ``None`` for
    a video that is gone or whose analysis is rewound (a re-analysis is under way: it starts the step again when it
    ends)."""
    row = (await session.execute(_CLOCK, {'photo': photo_key, 'project': project_id})).first()
    if row is None:
        return None
    return VideoClock(row.video_key, row.start_utc, row.end_utc, row.duration_s)


_SPANS = text(
    'SELECT track_no, start_s, end_s, best_t_s FROM video_object_tracks '
    'WHERE photo_key = :photo ORDER BY track_no LIMIT :cap'
)


async def track_spans(session: AsyncSession, photo_key: int) -> list[TrackSpan]:
    """The moments of the video's object tracks, in track order (the primary key)."""
    rows = await session.execute(_SPANS, {'photo': photo_key, 'cap': TRACKS_MAX})
    return [TrackSpan(r.track_no, r.start_s, r.end_s, r.best_t_s) for r in rows]


_STORE = text(
    'UPDATE video_object_tracks t SET start_utc = u.start_utc, end_utc = u.end_utc, '
    'start_lat = u.start_lat, start_lon = u.start_lon, end_lat = u.end_lat, end_lon = u.end_lon, '
    'best_lat = u.best_lat, best_lon = u.best_lon, path_m = u.path_m '
    'FROM unnest(:nos, :start_utc, :end_utc, :start_lat, :start_lon, :end_lat, :end_lon, '
    ':best_lat, :best_lon, :path_m) '
    'AS u(track_no, start_utc, end_utc, start_lat, start_lon, end_lat, end_lon, best_lat, best_lon, path_m) '
    'WHERE t.photo_key = :photo AND t.track_no = u.track_no '
    'AND (t.start_utc, t.end_utc, t.start_lat, t.start_lon, t.end_lat, t.end_lon, t.best_lat, t.best_lon, '
    't.path_m) IS DISTINCT FROM (u.start_utc, u.end_utc, u.start_lat, u.start_lon, u.end_lat, u.end_lon, '
    'u.best_lat, u.best_lon, u.path_m)'
).bindparams(
    bindparam('nos', type_=ARRAY(Integer())),
    bindparam('start_utc', type_=ARRAY(DateTime(timezone=True))),
    bindparam('end_utc', type_=ARRAY(DateTime(timezone=True))),
    bindparam('start_lat', type_=ARRAY(DOUBLE_PRECISION())),
    bindparam('start_lon', type_=ARRAY(DOUBLE_PRECISION())),
    bindparam('end_lat', type_=ARRAY(DOUBLE_PRECISION())),
    bindparam('end_lon', type_=ARRAY(DOUBLE_PRECISION())),
    bindparam('best_lat', type_=ARRAY(DOUBLE_PRECISION())),
    bindparam('best_lon', type_=ARRAY(DOUBLE_PRECISION())),
    bindparam('path_m', type_=ARRAY(REAL())),
)


def _column(places: Sequence[TrackPlace], pick: Any) -> list[Any]:
    return [pick(p) for p in places]


async def store_places(session: AsyncSession, photo_key: int, places: Sequence[TrackPlace]) -> None:
    """Write the time and place of the video's tracks in one statement; a row that already holds the same values is
    not touched."""
    if not places:
        return
    await session.execute(
        _STORE,
        {
            'photo': photo_key,
            'nos': _column(places, lambda p: p.track_no),
            'start_utc': _column(places, lambda p: p.start_utc),
            'end_utc': _column(places, lambda p: p.end_utc),
            'start_lat': _column(places, lambda p: None if p.start is None else p.start[0]),
            'start_lon': _column(places, lambda p: None if p.start is None else p.start[1]),
            'end_lat': _column(places, lambda p: None if p.end is None else p.end[0]),
            'end_lon': _column(places, lambda p: None if p.end is None else p.end[1]),
            'best_lat': _column(places, lambda p: None if p.best is None else p.best[0]),
            'best_lon': _column(places, lambda p: None if p.best is None else p.best[1]),
            'path_m': _column(places, lambda p: p.path_m),
        },
    )


_POSITIONS = ('start_lat', 'start_lon', 'end_lat', 'end_lon', 'best_lat', 'best_lon')
_ROUNDED = tuple(f'round({c}::numeric, :decimals)::float8' for c in _POSITIONS)
_KEYS = bindparam('keys', type_=ARRAY(BigInteger()))
# the path length comes from the exact points: it goes with the positions under ``drop``, and stays when rounding
_DROP_POSITIONS = text(
    'UPDATE video_object_tracks SET '  # nosec B608  constant column names; keys are bound
    + ', '.join(f'{c} = NULL' for c in (*_POSITIONS, 'path_m'))
    + ' WHERE photo_key = ANY(:keys) AND num_nonnulls('
    + ', '.join((*_POSITIONS, 'path_m'))
    + ') > 0'
).bindparams(_KEYS)
_ROUND_POSITIONS = text(
    'UPDATE video_object_tracks SET '  # nosec B608  constant column names; keys and decimals are bound
    + ', '.join(f'{c} = {r}' for c, r in zip(_POSITIONS, _ROUNDED, strict=True))
    + f' WHERE photo_key = ANY(:keys) AND ({", ".join(_POSITIONS)}) '
    + f'IS DISTINCT FROM ({", ".join(_ROUNDED)})'
).bindparams(_KEYS)


async def limit_positions(session: AsyncSession, photo_keys: Sequence[int], policy: str) -> None:
    """The stored positions of the tracks of the videos among ``photo_keys`` as ``policy`` allows: none under
    ``drop``, rounded under ``store_coarse``, untouched under ``store``."""
    if serves_towns(policy) or not photo_keys:
        return
    params: dict[str, Any] = {'keys': sorted(set(photo_keys))}
    if serves_places(policy):
        await session.execute(_ROUND_POSITIONS, {**params, 'decimals': COARSE_DECIMALS})
    else:
        await session.execute(_DROP_POSITIONS, params)


__all__ = [
    'KIND',
    'TRACKS_MAX',
    'VideoClock',
    'WaitingVideo',
    'limit_positions',
    'lock_analysed_video',
    'store_places',
    'track_spans',
    'videos_needing_places',
]
