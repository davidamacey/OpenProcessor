"""The answer documents of the front's photo-path calls, parsed into values.

The front and this client are one contract: a document that does not fit is a
:class:`PhotoPathCallError`, not data to guess from.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

from src.clients.photo_path_errors import PhotoPathCallError, PhotoPathError
from src.config.env import env_float
from src.domain.capture_metadata import CaptureLocation, CaptureMetadata
from src.domain.content_ref import ContentRef
from src.domain.gps_track import (
    TRACKS_READER_VERSION,
    AudioStreamFacts,
    FileTracks,
    StreamFacts,
    TrackFix,
    VideoStreamFacts,
)
from src.domain.storage_keys import python_key


if TYPE_CHECKING:
    from collections.abc import Mapping

#: The `tracks` call reads one video; the front bounds the read by the base plus the per-gigabyte
#: part times the size (``OP_EXIFTOOL_TRACKS_TIMEOUT_*``, at most four hours), and this client
#: waits that long plus a margin.
TRACKS_TIMEOUT_BASE_VAR = 'OP_EXIFTOOL_TRACKS_TIMEOUT_BASE_S'
TRACKS_TIMEOUT_PER_GB_VAR = 'OP_EXIFTOOL_TRACKS_TIMEOUT_PER_GB_S'
TRACKS_MAX_BOUND_SECONDS = 4 * 3600.0
TRACKS_READ_MARGIN_SECONDS = 30.0
_GIB = 1024**3


@dataclass(frozen=True)
class Fingerprint(ContentRef):
    """A :class:`ContentRef` and the oriented size of the picture, read from its header."""

    width: int
    height: int


@dataclass(frozen=True)
class RawPreview:
    """The JPEG a camera RAW carries, kept in the store; ``key`` is in the Python form
    (``store/projects/<key>/derived/raw_previews/...``) and ``created`` says this call made it.
    A file with a RAW name that is a picture of its own (a JPEG, a PNG, ...) has no ``key``: the
    file itself is what the engine decodes, and ``size`` is the file's.

    ``full_size`` is the upright ``(width, height)`` a full decode of the RAW yields (LibRaw, read from the
    headers): what the photo is stored at when the preview serves, and what the hybrid rule compares the
    preview against. ``None`` for a picture of its own and for a RAW LibRaw cannot read, which is a photo only
    through its preview."""

    key: str | None
    size: int
    created: bool
    full_size: tuple[int, int] | None


# ---------------------------------------------------------------- wire parsing


def capture_from_document(document: Mapping[str, Any]) -> CaptureMetadata:
    fields = dict(document)
    location = fields.pop('location', None)
    keywords = tuple(fields.pop('keywords_read', ()) or ())
    try:
        return CaptureMetadata(
            **fields,
            keywords_read=keywords,
            location=None if location is None else CaptureLocation(**location),
        )
    except TypeError as exc:
        raise PhotoPathCallError(
            f'the capture document does not fit CaptureMetadata: {exc}'
        ) from exc


def raw_preview_of(entry: Mapping[str, Any]) -> RawPreview:
    kept = entry['preview_key']
    width, height = entry['full_width'], entry['full_height']
    if (width is None) != (height is None):
        raise PhotoPathCallError(f'a raw_preview answer has one full side only: {entry!r}')
    return RawPreview(
        key=None if kept is None else python_key(kept),
        size=entry['size'],
        created=entry['created'],
        full_size=None if width is None else (width, height),
    )


def content_of(entry: Mapping[str, Any]) -> ContentRef:
    return ContentRef(
        size=entry['size'],
        imohash=entry['imohash'],
        sha256=entry['sha256'],
        mtime_ns=entry.get('mtime_ns'),
    )


def fingerprint_of(entry: Mapping[str, Any]) -> Fingerprint:
    return Fingerprint(
        size=entry['size'],
        imohash=entry['imohash'],
        sha256=entry['sha256'],
        mtime_ns=entry.get('mtime_ns'),
        width=entry['width'],
        height=entry['height'],
    )


def error_of(entry: Mapping[str, Any], subject: str) -> PhotoPathError | None:
    error = entry.get('error')
    if error is None:
        return None
    return PhotoPathError(
        key=subject, kind=str(error.get('kind', 'failed')), detail=str(error.get('detail', ''))
    )


_TRACKS_KEYS = {'reader', 'has_track', 'device', 'content_identifier', 'streams', 'segments'}


_STREAMS_KEYS = {
    'duration_s',
    'width',
    'height',
    'frame_rate',
    'rotation_deg',
    'start_offset_s',
    'container',
    'video',
    'audio',
}


_VIDEO_KEYS = {'fourcc', 'codec_string', 'bit_depth', 'transfer'}


_AUDIO_KEYS = {'fourcc', 'codec_string'}


_POINT_KEYS = {'t_utc', 't_media_s', 'lat', 'lon', 'alt_m', 'speed_mps', 'heading_deg'}


def _closed(document: Mapping[str, Any], keys: set[str], what: str) -> None:
    """Refuse a wire object whose keys are not exactly ``keys``: the front and this client are one
    contract, so a difference is a bug on one side, not data to guess from."""
    if set(document) != keys:
        raise PhotoPathCallError(
            f'the tracks answer has the wrong keys in {what}: '
            f'unexpected {sorted(set(document) - keys)}, missing {sorted(keys - set(document))}'
        )


def _fix_of(point: Mapping[str, Any]) -> TrackFix:
    _closed(point, _POINT_KEYS, 'a point')
    return TrackFix(
        t_utc=datetime.fromisoformat(point['t_utc']),
        lat=point['lat'],
        lon=point['lon'],
        t_media_s=point['t_media_s'],
        alt_m=point['alt_m'],
        speed_mps=point['speed_mps'],
        heading_deg=point['heading_deg'],
    )


def _streams_of(streams: Mapping[str, Any]) -> StreamFacts:
    _closed(streams, _STREAMS_KEYS, 'streams')
    video, audio = streams['video'], streams['audio']
    if video is not None:
        _closed(video, _VIDEO_KEYS, 'streams.video')
    if audio is not None:
        _closed(audio, _AUDIO_KEYS, 'streams.audio')
    return StreamFacts(
        duration_s=streams['duration_s'],
        width=streams['width'],
        height=streams['height'],
        frame_rate=streams['frame_rate'],
        rotation_deg=streams['rotation_deg'],
        container=streams['container'],
        start_offset_s=streams['start_offset_s'],
        video=None if video is None else VideoStreamFacts(**video),
        audio=None if audio is None else AudioStreamFacts(**audio),
    )


def tracks_from_document(document: Mapping[str, Any]) -> FileTracks:
    try:
        _closed(document, _TRACKS_KEYS, 'tracks')
        if document['reader'] != TRACKS_READER_VERSION:
            msg = (
                f'the front reads tracks as {document["reader"]!r}, '
                f'this code stores {TRACKS_READER_VERSION!r}'
            )
            raise ValueError(msg)
        segments = []
        for segment in document['segments']:
            _closed(segment, {'points'}, 'a segment')
            segments.append(tuple(_fix_of(p) for p in segment['points']))
        return FileTracks(
            has_track=document['has_track'],
            device=document['device'],
            content_identifier=document['content_identifier'],
            streams=_streams_of(document['streams']),
            segments=tuple(segments),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise PhotoPathCallError(f'the tracks answer does not fit FileTracks: {exc}') from exc


def tracks_read_timeout(size_bytes: int) -> float:
    """How long to wait for the front's ``tracks`` read of a file of ``size_bytes``: the front's own
    bound for that size (``OP_EXIFTOOL_TRACKS_TIMEOUT_BASE_S`` plus ``..._PER_GB_S`` per gigabyte,
    at most four hours) and a margin for the queue and the answer."""
    base = env_float(TRACKS_TIMEOUT_BASE_VAR, 30.0, minimum=0.001, maximum=3600.0)
    per_gb = env_float(TRACKS_TIMEOUT_PER_GB_VAR, 60.0, minimum=0.0, maximum=3600.0)
    bound = min(base + per_gb * size_bytes / _GIB, TRACKS_MAX_BOUND_SECONDS)
    return math.ceil(bound) + TRACKS_READ_MARGIN_SECONDS
