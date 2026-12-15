"""A GPS track on a video's own timeline (chapter 4 ``INTERFACE.md`` section 15.3), as pure rules.

``t_s`` is seconds on the video's media timeline, the value ``HTMLMediaElement.currentTime`` reports.
A point read from the video's timed metadata carries ``t_media_s`` (ExifTool's QuickTime ``SampleTime``,
https://exiftool.org/TagNames/QuickTime.html) and needs no clock; any other point is placed by its UTC
time minus the video's ``start_utc``. A track breaks into segments where its own spacing says the
recording stopped; the player interpolates only inside one segment.
"""

from __future__ import annotations

import datetime as dt
import itertools
import math
import statistics
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal


if TYPE_CHECKING:
    from collections.abc import Sequence


VIDEO_TRACK_MIN_GAP_S: Final = 10
GAP_SPACINGS: Final = 3
VIDEO_TRACK_MAX_POINTS: Final = 7_200
VIDEO_ALONG_LOOKBACK_S: Final = 86_400
"""The longest single video file looked for when listing the videos along a track: a video that started
more than a day before the track's start is not listed."""
GPX_TRACK_LOOKBACK_S: Final = 604_800
"""A covering GPX track starts at most seven days before the video; it keeps the read to a week of tracks."""
GPX_POINT_MARGIN_S: Final = 60
GPX_POINTS_PER_SECOND: Final = 1
GPX_ESTIMATE_MARGIN: Final = 120

Alignment = Literal['sample_time', 'utc', 'none']


@dataclass(frozen=True)
class StoredPoint:
    """A row of ``media_track_points`` as the rules read it."""

    seq: int
    t_utc: dt.datetime
    lat: float
    lon: float
    alt_m: float | None
    speed_mps: float | None
    heading_deg: float | None
    t_media_s: float | None


@dataclass(frozen=True)
class TimedPoint:
    """A point on the video's timeline."""

    t_s: float
    lat: float
    lon: float
    alt_m: float | None
    speed_mps: float | None
    heading_deg: float | None


Segment = list[TimedPoint]


def media_times(
    points: Sequence[StoredPoint], start_utc: dt.datetime | None
) -> tuple[Alignment, Segment]:
    """The points of one ``media_tracks`` row on the video's timeline: by their own sample times when
    every point has one, else by UTC against ``start_utc``, else not at all (``'none'``)."""
    sampled = [
        TimedPoint(p.t_media_s, p.lat, p.lon, p.alt_m, p.speed_mps, p.heading_deg)
        for p in points
        if p.t_media_s is not None
    ]
    if points and len(sampled) == len(points):
        return 'sample_time', sampled
    if not points or start_utc is None:
        return 'none', []
    return 'utc', [
        TimedPoint(
            (p.t_utc - start_utc).total_seconds(),
            p.lat,
            p.lon,
            p.alt_m,
            p.speed_mps,
            p.heading_deg,
        )
        for p in points
    ]


def combine_alignment(rows: Sequence[Alignment]) -> Alignment:
    """The alignment of a track made of several rows: ``'none'`` rows count for nothing; the rest are
    ``'sample_time'`` only when every one is."""
    timed = [a for a in rows if a != 'none']
    if not timed:
        return 'none'
    return 'sample_time' if all(a == 'sample_time' for a in timed) else 'utc'


def gap_threshold(times: Sequence[float]) -> float:
    """The spacing above which a row breaks: ``max(VIDEO_TRACK_MIN_GAP_S, 3 x the median spacing)``, so a
    coarse row or a sparse GPX logger stays whole and a hole in a one-hertz row splits."""
    spacings = [b - a for a, b in itertools.pairwise(times)]
    if not spacings:
        return float(VIDEO_TRACK_MIN_GAP_S)
    return max(float(VIDEO_TRACK_MIN_GAP_S), GAP_SPACINGS * statistics.median(spacings))


def split_segments(points: Sequence[TimedPoint]) -> list[Segment]:
    """One ``media_tracks`` row cut where two consecutive points are further apart than
    :func:`gap_threshold`. Rows are never joined: the caller splits each row on its own."""
    ordered = sorted(points, key=lambda p: p.t_s)
    if not ordered:
        return []
    limit = gap_threshold([p.t_s for p in ordered])
    segments: list[Segment] = [[ordered[0]]]
    for before, after in itertools.pairwise(ordered):
        if after.t_s - before.t_s > limit:
            segments.append([])
        segments[-1].append(after)
    return segments


def clip_to_video(segments: Sequence[Segment], duration_s: float | None) -> list[Segment]:
    """The points with ``0 <= t_s <= duration_s``, and in each segment the nearest point before 0 and after
    the end, so the marker has a place at the edges. A segment with no point inside is kept only when it
    runs across the whole video (a point on both sides). An unknown duration has no end."""
    high = math.inf if duration_s is None else duration_s
    kept: list[Segment] = []
    for segment in segments:
        before = [p for p in segment if p.t_s < 0]
        inside = [p for p in segment if 0 <= p.t_s <= high]
        after = [p for p in segment if p.t_s > high]
        if inside or (before and after):
            kept.append([*before[-1:], *inside, *after[:1]])
    return kept


def covered_span(
    segments: Sequence[Segment], duration_s: float | None
) -> tuple[float, float] | None:
    """The first and last second of the video the served points reach, ``None`` for no point."""
    times = [p.t_s for s in segments for p in s]
    if not times:
        return None
    low = max(0.0, min(times))
    high = max(times) if duration_s is None else min(duration_s, max(times))
    return low, high


def thin(
    segments: Sequence[Segment], max_points: int = VIDEO_TRACK_MAX_POINTS
) -> tuple[list[Segment], bool]:
    """At most ``max_points`` points over all segments: every k-th point of each segment plus its first and
    last, k the least that fits. More segments than the bound can hold keep their first segments only."""
    total = sum(len(s) for s in segments)
    if total <= max_points:
        return list(segments), False
    longest = max(len(s) for s in segments)
    for k in range(math.ceil(total / max_points), longest + 1):
        thinned = [[p for i, p in enumerate(s) if i % k == 0 or i == len(s) - 1] for s in segments]
        if sum(len(s) for s in thinned) <= max_points:
            return thinned, True
    ends = [[s[0], s[-1]] if len(s) > 1 else list(s) for s in segments]
    kept: list[Segment] = []
    used = 0
    for segment in ends:
        if used + len(segment) > max_points:
            break
        kept.append(segment)
        used += len(segment)
    return kept, True


def stride_for(estimate: int) -> int:
    """Read every n-th point (by ``seq``) so about ``estimate`` stored points fit the bound."""
    return max(1, math.ceil(estimate / VIDEO_TRACK_MAX_POINTS))


def gpx_point_estimate(duration_s: float | None) -> int:
    """The stored points of a GPX track over a video: at most one a second, plus a margin. An unknown
    duration is estimated at the bound (no thinning by stride)."""
    if duration_s is None:
        return VIDEO_TRACK_MAX_POINTS
    return math.ceil(duration_s) * GPX_POINTS_PER_SECOND + GPX_ESTIMATE_MARGIN


def gpx_point_range(start: dt.datetime, end: dt.datetime) -> tuple[dt.datetime, dt.datetime]:
    """The UTC range of the GPX points read for a video: its span with a margin on both sides."""
    margin = dt.timedelta(seconds=GPX_POINT_MARGIN_S)
    return start - margin, end + margin


def best_covering(
    spans: Sequence[tuple[dt.datetime, dt.datetime]], start: dt.datetime, end: dt.datetime
) -> int | None:
    """The index of the track span that overlaps ``[start, end]`` the most (the first listed on a tie), or
    ``None`` when none is listed."""
    best: tuple[float, int] | None = None
    for index, (low, high) in enumerate(spans):
        overlap = (min(high, end) - max(low, start)).total_seconds()
        if best is None or overlap > best[0]:
            best = (overlap, index)
    return None if best is None else best[1]


def iso_utc(moment: dt.datetime) -> str:
    """``moment`` as a UTC instant on the wire: ``2026-06-14T08:12:00Z``."""
    return moment.astimezone(dt.UTC).isoformat().removesuffix('+00:00') + 'Z'
