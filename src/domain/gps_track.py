"""GPS tracks and the stream facts of a video: the values the ``tracks`` call of the Rust front
answers, as frozen dataclasses (``INTERFACE.md`` section 14).

Pure: no database, no clock, no network.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal


if TYPE_CHECKING:
    from datetime import datetime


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
