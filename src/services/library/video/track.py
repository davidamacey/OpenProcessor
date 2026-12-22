"""``GET {L}/videos/{image_id}/track``: where the video was, second by second, on the video's own timeline.

Which track: the video's own (``media_tracks.video_key``), else the GPX track that overlaps the video
the most (:func:`~src.domain.video_track_time.best_covering`), else none. The points are read in one
statement for all of a choice's rows, thinned by stride in SQL and cut into segments, clipped to the
video and bounded in Python (:mod:`src.domain.video_track_time`). Every sentence the screen shows is
served here: the screen places them and writes none.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from src.db.repos import library_video_reads as reads
from src.db.repos.library_track_reads import track_by_id
from src.domain.gps_track import TrackFix, apply_track_policy
from src.domain.list_totals import Total
from src.domain.video_track_time import (
    Alignment,
    Segment,
    StoredPoint,
    best_covering,
    clip_to_video,
    combine_alignment,
    covered_span,
    gpx_point_estimate,
    gpx_point_range,
    iso_utc,
    media_times,
    split_segments,
    stride_for,
    thin,
)
from src.domain.wire_ids import to_wire
from src.schemas.curation.library_video import (
    TrackVideos,
    TrackVideosQuery,
    VideoAlong,
    VideoTrack,
    VideoTrackPoint,
    VideoTrackSegment,
    VideoTrackState,
)
from src.services.curation.image_facts import stored_file_name
from src.services.curation.list_cursor import cursor_carry, decode_cursor_state, split_rows
from src.services.library.exclusion_filters import view_filter
from src.services.library.metadata.tracks import WIRE_SOURCE_KIND
from src.services.library.query import library_scope


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


EMPTY_TITLE: Final = 'No route to show'
NO_MAP_TITLE: Final = 'No map for this library'
NO_MAP_NOTE: Final = 'The video still plays.'
GAP_NOTE: Final = 'No GPS position for this moment.'
NOTES: Final[dict[str, str]] = {
    'no_track': 'This video has no GPS track, and no GPS file in this library covers its time.',
    'not_stored': (
        'This library does not keep GPS tracks (its location setting), so the video plays without a map.'
    ),
    'no_time': (
        "This video's start time has no time zone, so its GPS positions cannot be matched to the "
        'moments of the video.'
    ),
    'outside': 'The GPS track found for this video does not cover the time the video runs.',
}
_SOURCE_VIDEO_LABEL: Final = 'GPS from the video'
_SOURCE_VIDEO_CAPTION: Final = "From the video's own GPS"


@dataclass(frozen=True)
class TrackChoice:
    """The ``media_tracks`` rows the map uses for a video, or the state that says why there are none."""

    state: VideoTrackState | None
    rows: Sequence[Mapping[str, Any]]
    embedded: bool


async def choose_track(
    session: AsyncSession, project_id: uuid.UUID, video: Mapping[str, Any], policy: str
) -> TrackChoice:
    """Embedded tracks first, else the covering GPX track with the largest overlap (read only then)."""
    if policy == 'drop':
        return TrackChoice('not_stored', [], embedded=False)
    embedded = await reads.embedded_tracks(session, project_id, video['video_key'])
    if embedded:
        return TrackChoice(None, embedded, embedded=True)
    start = video['start_utc']
    if start is None:
        return TrackChoice('no_time', [], embedded=False)
    covering = await reads.covering_tracks(
        session, project_id, start=start, end=video['end_utc'] or start
    )
    best = best_covering(
        [(r['start_utc'], r['end_utc']) for r in covering], start, video['end_utc'] or start
    )
    if best is None:
        return TrackChoice('no_track', [], embedded=False)
    return TrackChoice(None, [covering[best]], embedded=False)


def _stored(row: Mapping[str, Any]) -> StoredPoint:
    return StoredPoint(
        seq=row['seq'],
        t_utc=row['t_utc'],
        lat=row['lat'],
        lon=row['lon'],
        alt_m=row['alt_m'],
        speed_mps=row['speed_mps'],
        heading_deg=row['heading_deg'],
        t_media_s=row['t_media_s'],
    )


def _within(points: list[StoredPoint], policy: str) -> list[StoredPoint]:
    """The points as ``policy`` serves them: a track still stored in full after the policy was
    tightened is thinned and rounded as the purge will store it."""
    if policy == 'store':
        return points
    fixes = [
        TrackFix(p.t_utc, p.lat, p.lon, p.t_media_s, p.alt_m, p.speed_mps, p.heading_deg)
        for p in points
    ]
    return [
        StoredPoint(seq, f.t_utc, f.lat, f.lon, f.alt_m, f.speed_mps, f.heading_deg, f.t_media_s)
        for seq, f in enumerate(apply_track_policy(fixes, policy))
    ]


async def read_segments(
    session: AsyncSession, choice: TrackChoice, video: Mapping[str, Any], policy: str
) -> tuple[Alignment, list[Segment], int]:
    """The segments of every row of the choice on the video's timeline, the alignment they share, and
    the stride the points were read at."""
    rows = choice.rows
    if choice.embedded:
        estimate = sum(r['n_points'] for r in rows)
        low, high = min(r['start_utc'] for r in rows), max(r['end_utc'] for r in rows)
    else:
        estimate = gpx_point_estimate(video['duration_s'])
        low, high = gpx_point_range(video['start_utc'], video['end_utc'] or video['start_utc'])
    stride = stride_for(estimate)
    found = await reads.track_points(
        session,
        track_keys=[r['track_key'] for r in rows],
        last_seqs=[r['n_points'] - 1 for r in rows],
        stride=stride,
        time_from=low,
        time_to=high,
    )
    by_track: dict[int, list[StoredPoint]] = {r['track_key']: [] for r in rows}
    for point in found:
        by_track[point['track_key']].append(_stored(point))
    alignments: list[Alignment] = []
    segments: list[Segment] = []
    for row in rows:
        points = _within(by_track[row['track_key']], policy)
        alignment, timed = media_times(points, video['start_utc'])
        alignments.append(alignment)
        segments += split_segments(timed)
    return combine_alignment(alignments), segments, stride


def _empty(
    image_id: uuid.UUID,
    state: VideoTrackState,
    rows: Sequence[Mapping[str, Any]],
    alignment: Alignment = 'none',
) -> VideoTrack:
    return _wire(
        image_id, state, rows, alignment, [], thinned=False, duration_s=None, stored_in_full=False
    )


def _wire(
    image_id: uuid.UUID,
    state: VideoTrackState,
    rows: Sequence[Mapping[str, Any]],
    alignment: Alignment,
    segments: Sequence[Segment],
    *,
    thinned: bool,
    duration_s: float | None,
    stored_in_full: bool,
) -> VideoTrack:
    first = rows[0] if rows else None
    kind = None if first is None else WIRE_SOURCE_KIND[first['source_kind']]
    served = state == 'ok'
    span = covered_span(segments, duration_s)
    points = [p for s in segments for p in s]
    named = None if first is None else first['file_name']
    return VideoTrack(
        image_id=to_wire(image_id),
        track_id=None if first is None else str(first['track_id']),
        source_kind=kind,
        state=state,
        alignment=alignment,
        note='' if served else NOTES[state],
        empty_title='' if served else EMPTY_TITLE,
        no_map_title=NO_MAP_TITLE,
        no_map_note=NO_MAP_NOTE,
        source_label=_label(kind, named) if served else None,
        source_caption=_caption(kind, named) if served else None,
        gap_note=GAP_NOTE,
        interpolate=served and stored_in_full and all(r['policy_applied'] == 'store' for r in rows),
        covered_from_s=None if span is None else span[0],
        covered_to_s=None if span is None else span[1],
        bbox=(
            [
                min(p.lon for p in points),
                min(p.lat for p in points),
                max(p.lon for p in points),
                max(p.lat for p in points),
            ]
            if points
            else None
        ),
        segments=[
            VideoTrackSegment(
                points=[
                    VideoTrackPoint(
                        t_s=round(p.t_s, 3),
                        lat=p.lat,
                        lon=p.lon,
                        alt_m=p.alt_m,
                        speed_mps=p.speed_mps,
                        heading_deg=p.heading_deg,
                    )
                    for p in segment
                ]
            )
            for segment in segments
        ],
        thinned=thinned,
    )


def _label(kind: str | None, file_name: str | None) -> str:
    return _SOURCE_VIDEO_LABEL if kind == 'video' else f'GPS from {file_name}'


def _caption(kind: str | None, file_name: str | None) -> str:
    return _SOURCE_VIDEO_CAPTION if kind == 'video' else f'From {file_name}'


async def read_video_track(
    session: AsyncSession, project_id: uuid.UUID, image_id: uuid.UUID
) -> VideoTrack | None:
    """The track of a video on its own timeline, or ``None`` for a video this library does not hold.
    The session is inside ``project_tx``."""
    video = await reads.video_by_image_id(session, project_id, image_id)
    if video is None:
        return None
    policy = (await library_scope(session, project_id)).location_policy or 'store'
    choice = await choose_track(session, project_id, video, policy)
    if choice.state is not None:
        return _empty(image_id, choice.state, choice.rows)
    alignment, segments, stride = await read_segments(session, choice, video, policy)
    if alignment == 'none':
        return _empty(image_id, 'no_time', choice.rows)
    clipped = clip_to_video(segments, video['duration_s'])
    if not clipped:
        return _empty(image_id, 'outside', choice.rows, alignment)
    bounded, was_thinned = thin(clipped)
    return _wire(
        image_id,
        'ok',
        choice.rows,
        alignment,
        bounded,
        thinned=was_thinned or stride > 1,
        duration_s=video['duration_s'],
        stored_in_full=policy == 'store',
    )


async def read_track_videos(
    session: AsyncSession, project_id: uuid.UUID, track_id: uuid.UUID, query: TrackVideosQuery
) -> TrackVideos | None:
    """One page of the videos that ran over a track's time, by start time, with each video's offset from
    the track's start; ``None`` for a track this library does not hold. The first page counts (capped,
    inside a time budget), later pages carry the total in their cursor. Raises
    :class:`~src.services.curation.list_cursor.CursorError` for a foreign cursor. The session is inside
    ``project_tx``. A track an exclusion rule covers is ``None`` too."""
    view = await view_filter(session, project_id)
    track = await track_by_id(session, project_id, track_id, view.tracks, view.params)
    if track is None:
        return None
    start, end = track['start_utc'], track['end_utc']
    state = None if query.cursor is None else decode_cursor_state(query.cursor, reads.ALONG_SORT)
    carried = (
        None
        if query.cursor is None
        else cursor_carry(query.cursor, sort_id=reads.ALONG_SORT.sort_id)
    )
    total = (
        Total(carried['total'], carried['total_capped'], carried['total_unknown'])
        if carried
        else await reads.videos_along_total(
            session,
            project_id,
            track_start=start,
            track_end=end,
            view=view.on('v.photo_key'),
            view_params=view.params,
        )
    )
    rows = await reads.videos_along(
        session,
        project_id,
        track_start=start,
        track_end=end,
        after=None if state is None else state.after,
        limit=query.limit + 1,
        view=view.on('v.photo_key'),
        view_params=view.params,
    )
    kept, next_cursor = split_rows(rows, reads.ALONG_SORT, query.limit, total.as_wire())
    return TrackVideos(
        videos=[
            VideoAlong(
                image_id=to_wire(r['image_id']),
                file_name=stored_file_name(r['source_identifier'], r['path']),
                start_utc=iso_utc(r['start_utc']),
                duration_s=r['duration_s'],
                offset_s=(r['start_utc'] - start).total_seconds(),
            )
            for r in kept
        ],
        next_cursor=next_cursor,
        total=total.n,
        total_capped=total.capped,
        total_unknown=total.unknown,
    )
