"""When and where a tracked object was seen in a video, as pure rules (plan 15 section 4.4, step 1 of the follow-up pass).

An object track has a span on the video's own timeline (``start_s``, ``end_s``) and a best moment (``best_t_s``). Its
time is the video's start on the clock plus those seconds, and its place is where the camera was then: the position
read off the video's GPS segments (:mod:`src.domain.video_track_time`), which stand on the same timeline. A position is
**interpolated only inside one segment**: a gap between two segments is a stop of the recording (``split_segments``),
and a moment in it, before the first point or after the last, has no position. A segment of coarse positions (the
location policy ``store_coarse``) is never interpolated: the position at a moment is the nearest stored point of its
segment, so no finer position than the policy keeps is ever made up. ``path_m`` is the distance the camera travelled
while the track lasted, summed along the points of each segment inside the span (a gap is not travelled), ``None`` when
no segment touches the span.

A video with no clock (``video_start_utc`` ``None``) has no track time; its positions still come from segments aligned
by their own sample times.
"""

from __future__ import annotations

import datetime as dt
import itertools
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from src.domain.library_events import haversine_km


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.domain.video_track_time import Segment, TimedPoint

PLACES_VERSION: Final = '1'
"""The version of these rules, the version of the ledger's analyser: another version places every video again."""

LatLon = tuple[float, float]


@dataclass(frozen=True)
class TrackSpan:
    """The moments of one object track on the video's timeline."""

    track_no: int
    start_s: float
    end_s: float
    best_t_s: float


@dataclass(frozen=True)
class TrackPlace:
    """When and where one track was seen; every part is ``None`` when it is not known."""

    track_no: int
    start_utc: dt.datetime | None
    end_utc: dt.datetime | None
    start: LatLon | None
    end: LatLon | None
    best: LatLon | None
    path_m: float | None


def _lerp_degrees(a: float, b: float, share: float) -> float:
    return a + (b - a) * share


def _lerp_longitude(a: float, b: float, share: float) -> float:
    """Along the shorter way round the globe, so a segment that crosses the antimeridian does not swing through 0."""
    delta = (b - a + 180.0) % 360.0 - 180.0
    return (a + delta * share + 180.0) % 360.0 - 180.0


def _between(before: TimedPoint, after: TimedPoint, t_s: float) -> LatLon:
    share = (t_s - before.t_s) / (after.t_s - before.t_s)
    return (
        _lerp_degrees(before.lat, after.lat, share),
        _lerp_longitude(before.lon, after.lon, share),
    )


def _inside(segment: Segment, t_s: float) -> bool:
    return segment[0].t_s <= t_s <= segment[-1].t_s


def _position_in(segment: Segment, t_s: float, *, interpolate: bool) -> LatLon:
    """The position at ``t_s`` of a segment that spans it."""
    for before, after in itertools.pairwise(segment):
        if before.t_s <= t_s <= after.t_s:
            if not interpolate:
                nearer = before if t_s - before.t_s <= after.t_s - t_s else after
                return nearer.lat, nearer.lon
            if after.t_s == before.t_s:
                return before.lat, before.lon
            return _between(before, after, t_s)
    only = segment[0]
    return only.lat, only.lon


def position_at(segments: Sequence[Segment], t_s: float, *, interpolate: bool) -> LatLon | None:
    """Where the camera was at ``t_s`` seconds into the video, or ``None`` when no segment spans that moment."""
    for segment in segments:
        if segment and _inside(segment, t_s):
            return _position_in(segment, t_s, interpolate=interpolate)
    return None


def _cut(segment: Segment, low: float, high: float, *, interpolate: bool) -> list[LatLon]:
    """The points of ``segment`` between ``low`` and ``high``; with ``interpolate`` the span's own ends where the
    segment spans them, so a track that starts between two points is measured from where it started."""
    if segment[-1].t_s < low or segment[0].t_s > high:
        return []
    inner = [(p.lat, p.lon) for p in segment if low <= p.t_s <= high]
    if not interpolate:
        return inner
    head = [_position_in(segment, low, interpolate=True)] if _inside(segment, low) else []
    tail = [_position_in(segment, high, interpolate=True)] if _inside(segment, high) else []
    return [*head, *inner, *tail]


def path_between(
    segments: Sequence[Segment], start_s: float, end_s: float, *, interpolate: bool
) -> float | None:
    """The metres the camera travelled between the two moments, along each segment's points (a gap between
    segments is not travelled); ``None`` when no segment has a point or a span inside them."""
    low, high = min(start_s, end_s), max(start_s, end_s)
    touched = False
    total = 0.0
    for segment in segments:
        if not segment:
            continue
        cut = _cut(segment, low, high, interpolate=interpolate)
        if not cut:
            continue
        touched = True
        total += sum(haversine_km(a, b) for a, b in itertools.pairwise(cut)) * 1000.0
    return total if touched else None


def utc_at(video_start_utc: dt.datetime | None, t_s: float) -> dt.datetime | None:
    """The clock time ``t_s`` seconds into the video, ``None`` for a video with no clock."""
    return None if video_start_utc is None else video_start_utc + dt.timedelta(seconds=t_s)


def place_track(
    span: TrackSpan,
    segments: Sequence[Segment],
    *,
    video_start_utc: dt.datetime | None,
    interpolate: bool,
) -> TrackPlace:
    """The time and place of one track (see the module doc)."""
    return TrackPlace(
        span.track_no,
        utc_at(video_start_utc, span.start_s),
        utc_at(video_start_utc, span.end_s),
        position_at(segments, span.start_s, interpolate=interpolate),
        position_at(segments, span.end_s, interpolate=interpolate),
        position_at(segments, span.best_t_s, interpolate=interpolate),
        path_between(segments, span.start_s, span.end_s, interpolate=interpolate),
    )
