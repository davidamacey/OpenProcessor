"""GPS tracks and the stream facts of a video: the values the ``tracks`` call of the Rust front
answers, as frozen dataclasses (``INTERFACE.md`` section 14).

Pure: no database, no clock, no network.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Final, Literal

from src.domain.capture_metadata import CaptureMetadata, _gps_offset
from src.domain.location_policy import COARSE_DECIMALS, LOCATION_POLICIES


if TYPE_CHECKING:
    from collections.abc import Sequence


TRACKS_READER_VERSION: Final = 'tracks@3'
"""The version of the front's ``tracks`` reader, stored with every video it read
(``library_videos.tracks_reader``). The media scan reads a file again whose stored version is not this
one, so a change of what the reader gives for a file (which fixes it keeps, which stream facts it
reads) reaches the videos already stored. Keep it equal to ``READER_VERSION`` in
``native/op_media/src/tracks/mod.rs``: the front sends its own with every answer and a mismatch is
refused. ``tracks@2`` drops GoPro fixes recorded without a satellite lock, ``tracks@3`` reads a GoPro
speed in the unit the ExifTool version prints it in; a video stored before the versions has none
(``NULL``)."""


@dataclass(frozen=True)
class TrackFix:
    """One timed fix. ``t_media_s`` is the fix's time on the video's media timeline (ExifTool's
    ``SampleTime`` plus its offset inside the sample); ``None`` for a format with no timed track and
    for a GPX point."""

    t_utc: datetime
    lat: float
    lon: float
    t_media_s: float | None = None
    alt_m: float | None = None
    speed_mps: float | None = None
    heading_deg: float | None = None


@dataclass(frozen=True)
class VideoStreamFacts:
    """The video stream: ``fourcc`` is the sample entry, ``codec_string`` the RFC 6381 value."""

    fourcc: str
    codec_string: str | None
    bit_depth: int | None
    transfer: Literal['sdr', 'hlg', 'pq'] | None


@dataclass(frozen=True)
class AudioStreamFacts:
    """The first audio stream."""

    fourcc: str
    codec_string: str | None


@dataclass(frozen=True)
class StreamFacts:
    """What the first ExifTool pass reads of a video without decoding a frame; ``width`` and
    ``height`` are the coded size and ``rotation_deg`` the clockwise turn of the display matrix."""

    duration_s: float | None
    width: int | None
    height: int | None
    frame_rate: float | None
    rotation_deg: Literal[0, 90, 180, 270] | None
    container: Literal['mp4', 'mov', '3gp'] | None
    video: VideoStreamFacts | None
    audio: AudioStreamFacts | None


@dataclass(frozen=True)
class FileTracks:
    """The answer of the ``tracks`` call for one file: the streams, the device, the Apple content
    identifier, and the thinned embedded track as segments of at most 3,600 points."""

    has_track: bool
    device: str | None
    content_identifier: str | None
    streams: StreamFacts
    segments: tuple[tuple[TrackFix, ...], ...]


def _naive_iso(moment: datetime) -> str:
    return (
        moment.astimezone(UTC)
        .replace(tzinfo=None)
        .isoformat(timespec='milliseconds' if moment.microsecond else 'seconds')
    )


def video_clock(
    capture: CaptureMetadata, tracks: FileTracks
) -> tuple[CaptureMetadata, datetime | None]:
    """The capture of a video once its own GPS track has been asked, and the UTC time of media time 0.

    A video whose offset source is ``none`` or ``make_table`` has no zone it can trust: its first
    fix gives the start (the fix's UTC time minus its place on the media timeline, a missing one
    counting as 0, because a GPS lock takes seconds), and with the container's local time the offset
    (``track_utc_delta``, rounded as the capture reader rounds a GPS offset). Any other offset source
    already has its UTC time and keeps it. ``None`` is a floating time: no start, no end."""
    fixes = [fix for segment in tracks.segments for fix in segment]
    if capture.offset_source in {'none', 'make_table'} and fixes:
        first = min(fixes, key=lambda f: f.t_utc)
        start = first.t_utc - timedelta(seconds=first.t_media_s or 0.0)
        local = None if capture.taken_local is None else datetime.fromisoformat(capture.taken_local)
        offset = None if local is None else _gps_offset(local.replace(tzinfo=UTC), start)
        return (
            replace(
                capture,
                taken_utc=_naive_iso(start),
                offset_minutes=offset,
                offset_source='track_utc_delta',
            ),
            start,
        )
    if capture.taken_utc is None:
        return capture, None
    return capture, datetime.fromisoformat(capture.taken_utc).replace(tzinfo=UTC)


# --- thinning and the location policy ------------------------------------------------------------

SEGMENT_MAX_POINTS: Final = 3_600
MAX_SEGMENTS: Final = 50
COARSE_SPACING_S: Final = 30
SIMPLIFIED_MAX_POSITIONS: Final = 500


class GpxRefusedError(ValueError):
    """A GPX file this code will not parse, with the reason in the message."""


def _every_bucket(fixes: Sequence[TrackFix], seconds: int) -> list[TrackFix]:
    """The first fix of each ``seconds``-wide bucket of the epoch, then the last fix of all."""
    kept: list[TrackFix] = []
    bucket: int | None = None
    for fix in fixes:
        this = math.floor(fix.t_utc.timestamp() / seconds)
        if this != bucket:
            bucket = this
            kept.append(fix)
    if fixes and kept[-1] is not fixes[-1]:
        kept.append(fixes[-1])
    return kept


def thin_per_second(fixes: Sequence[TrackFix]) -> list[TrackFix]:
    """At most one fix per second: the first of each second, plus the last. The kept fix keeps its
    own ``t_media_s``. ``fixes`` are in time order."""
    return _every_bucket(fixes, 1)


def _coarse(fix: TrackFix) -> TrackFix | None:
    lat, lon = round(fix.lat, COARSE_DECIMALS), round(fix.lon, COARSE_DECIMALS)
    if lat == 0 and lon == 0:
        return None
    return TrackFix(t_utc=fix.t_utc, lat=lat, lon=lon, t_media_s=fix.t_media_s)


def apply_track_policy(fixes: Sequence[TrackFix], policy: str) -> list[TrackFix]:
    """The fixes a project's ``location_policy`` lets it keep: ``store`` all, ``store_coarse`` one
    per 30 seconds rounded as ``coarse_location`` rounds, without altitude, speed and heading, and
    ``drop`` none (only ``has_track`` of the file says there was one). An unknown policy fails closed."""
    if policy not in LOCATION_POLICIES:
        msg = f'location_policy must be one of {LOCATION_POLICIES}, not {policy!r}'
        raise ValueError(msg)
    if policy == 'drop':
        return []
    if policy == 'store':
        return list(fixes)
    return [c for f in _every_bucket(fixes, COARSE_SPACING_S) if (c := _coarse(f)) is not None]


def cut_segments(fixes: Sequence[TrackFix]) -> list[tuple[TrackFix, ...]]:
    """``fixes`` in segments of at most :data:`SEGMENT_MAX_POINTS`; more than :data:`MAX_SEGMENTS`
    is refused."""
    segments = [
        tuple(fixes[start : start + SEGMENT_MAX_POINTS])
        for start in range(0, len(fixes), SEGMENT_MAX_POINTS)
    ]
    if len(segments) > MAX_SEGMENTS:
        msg = f'{len(segments)} segments of at most {SEGMENT_MAX_POINTS} points; at most {MAX_SEGMENTS}'
        raise GpxRefusedError(msg)
    return segments


@dataclass(frozen=True)
class SegmentSummary:
    """What a ``media_tracks`` row holds besides its points."""

    start_utc: datetime
    end_utc: datetime
    n_points: int
    bbox: tuple[float, float, float, float]
    simplified: dict[str, object]


def summarise(segment: Sequence[TrackFix]) -> SegmentSummary:
    """The span, count, box (west, south, east, north) and the GeoJSON ``LineString`` (``[lon, lat]``
    positions, at most :data:`SIMPLIFIED_MAX_POSITIONS`, always the first and last) of a segment."""
    if not segment:
        msg = 'a segment has at least one fix'
        raise ValueError(msg)
    step = max(1, math.ceil(len(segment) / SIMPLIFIED_MAX_POSITIONS))
    picked = list(segment[::step])
    if picked[-1] is not segment[-1]:
        picked[-1:] = [segment[-1]]
    lats, lons = [f.lat for f in segment], [f.lon for f in segment]
    return SegmentSummary(
        start_utc=segment[0].t_utc,
        end_utc=segment[-1].t_utc,
        n_points=len(segment),
        bbox=(min(lons), min(lats), max(lons), max(lats)),
        simplified={'type': 'LineString', 'coordinates': [[f.lon, f.lat] for f in picked]},
    )


# --- GPX ------------------------------------------------------------------------------------------


def _check_gpx_bytes(data: bytes, max_bytes: int) -> str:
    if len(data) > max_bytes:
        msg = f'a GPX file is at most {max_bytes} bytes, this one has {len(data)}'
        raise GpxRefusedError(msg)
    if b'\x00' in data:
        msg = 'a GPX file is UTF-8 text'
        raise GpxRefusedError(msg)
    if b'<!DOCTYPE' in data or b'<!ENTITY' in data:
        msg = 'a GPX file has no DTD or entity declaration'
        raise GpxRefusedError(msg)
    try:
        return data.decode('utf-8-sig')
    except UnicodeDecodeError as exc:
        msg = 'a GPX file is UTF-8 text'
        raise GpxRefusedError(msg) from exc


def as_utc(moment: datetime) -> datetime:
    return moment.replace(tzinfo=UTC) if moment.tzinfo is None else moment.astimezone(UTC)


def parse_gpx(data: bytes, *, max_bytes: int) -> tuple[str | None, list[tuple[TrackFix, ...]]]:
    """The creator and the segments of a GPX 1.0 or 1.1 file, parsed by ``gpxpy``.

    A file over ``max_bytes`` (``GPX_MAX_BYTES`` of ``src/core/upload_limits.py``), or with a ``<!DOCTYPE`` or ``<!ENTITY``, is refused before
    ``gpxpy`` sees it (GPX never needs one, which closes entity expansion whatever XML parser gpxpy
    uses). A point with no time, or at (0, 0), is dropped; each ``trkseg`` becomes at least one
    segment of at most :data:`SEGMENT_MAX_POINTS` points, and more than :data:`MAX_SEGMENTS` is refused.
    """
    text = _check_gpx_bytes(data, max_bytes)
    import gpxpy
    from gpxpy.gpx import GPXException

    try:
        gpx = gpxpy.parse(text)
    except (GPXException, ValueError) as exc:
        msg = f'not a GPX file: {exc}'
        raise GpxRefusedError(msg) from exc
    if gpx.version is None:
        # gpxpy accepts any well-formed XML; the GPX schema makes `version` a required attribute of the root.
        msg = 'not a GPX file: the root has no version'
        raise GpxRefusedError(msg)
    segments: list[tuple[TrackFix, ...]] = []
    for track in gpx.tracks:
        for part in track.segments:
            fixes = [
                TrackFix(
                    t_utc=as_utc(p.time),
                    lat=p.latitude,
                    lon=p.longitude,
                    alt_m=p.elevation,
                    speed_mps=p.speed,
                    heading_deg=p.course,
                )
                for p in part.points
                if p.time is not None and not (p.latitude == 0 and p.longitude == 0)
            ]
            fixes.sort(key=lambda f: f.t_utc)
            segments.extend(cut_segments(thin_per_second(fixes)))
    if len(segments) > MAX_SEGMENTS:
        msg = f'{len(segments)} segments; at most {MAX_SEGMENTS}'
        raise GpxRefusedError(msg)
    return gpx.creator or None, segments
