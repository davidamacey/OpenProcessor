"""The rows a video's detail and track routes read, as fakes of ``library_video_reads``: one world, the calls
it was asked for counted, no database."""

from __future__ import annotations

import datetime as dt
import uuid
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from src.domain.video_codec import VideoFacts


if TYPE_CHECKING:
    import pytest

MOTION_FACTS = VideoFacts(
    container='mov',
    codec='hvc1',
    codec_string='hvc1.2.4.L120.B0',
    audio_codec='mp4a.40.2',
    bit_depth=8,
    transfer='sdr',
    width=1440,
    height=1080,
    rotation_deg=0,
    frame_rate=30.0,
    size_bytes=900,
    duration_s=2.5,
)
"""The stream facts of a Live clip a Firefox cannot open (HEVC in a QuickTime file)."""
START = dt.datetime(2023, 10, 10, 12, 0, tzinfo=dt.UTC)
IMAGE_ID = uuid.UUID('8c1d2f4e-6a3b-4e57-9b0c-2d7e5f1a4c33')


def video_row(**over: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        'video_key': 1,
        'photo_key': 501,
        'image_id': IMAGE_ID,
        'source_identifier': 'Phone/2023/IMG_0001.MOV',
        'path': 'source/phone/IMG_0001.MOV',
        'source_state': 'present',
        'size_bytes': 450_000_000,
        'duration_s': 100.0,
        'start_utc': START,
        'end_utc': START + dt.timedelta(seconds=100),
        'container': 'mov',
        'codec': 'hvc1',
        'codec_string': 'hvc1.2.4.L153.B0',
        'audio_codec': 'mp4a.40.2',
        'bit_depth': 8,
        'transfer': 'sdr',
        'width': 3840,
        'height': 2160,
        'rotation_deg': 0,
        'start_offset_s': 0.0,
        'frame_rate': 29.97,
        'storyboard': None,
        'taken_local': '2023-10-10T14:00:00',
        'content_sha256': bytes.fromhex('ab12' * 16),
        'imohash': bytes.fromhex('cd34' * 8),
        'analysed_choice': None,
        'analysed_stages': None,
        'sample_every_s': None,
    }
    return {**row, **over}


def track_row(
    key: int = 10,
    *,
    kind: str = 'video_embedded',
    start: dt.datetime = START,
    seconds: float = 100.0,
    n_points: int = 101,
    policy: str = 'store',
    file_name: str = 'IMG_0001.MOV',
) -> dict[str, Any]:
    return {
        'track_key': key,
        'track_id': uuid.UUID(int=key),
        'source_kind': kind,
        'file_name': file_name,
        'n_points': n_points,
        'policy_applied': policy,
        'start_utc': start,
        'end_utc': start + dt.timedelta(seconds=seconds),
    }


def point_rows(
    key: int, times: list[float], *, start: dt.datetime = START, sample: bool = True
) -> list[dict[str, Any]]:
    return [
        {
            'track_key': key,
            'seq': i,
            't_utc': start + dt.timedelta(seconds=t),
            'lat': 38.7 + i * 1e-5,
            'lon': -9.1,
            'alt_m': 20.0,
            'speed_mps': 2.0,
            'heading_deg': None,
            't_media_s': t if sample else None,
        }
        for i, t in enumerate(times)
    ]


@dataclass
class World:
    """What the fake reads answer, and which reads ran."""

    video: dict[str, Any] | None = field(default_factory=video_row)
    embedded: list[dict[str, Any]] = field(default_factory=list)
    covering: list[dict[str, Any]] = field(default_factory=list)
    points: list[dict[str, Any]] = field(default_factory=list)
    policy: str = 'store'
    object_tracks: list[Any] = field(default_factory=list)
    """The ``ObjectTrack`` rows of the video's tracker."""
    in_view: bool = True
    """Whether the library's view keeps the video (a hide rule or the locked folder leaves it out)."""
    captions: list[Any] = field(default_factory=list)
    """``video_captions.TrackRow`` rows the caption read answers."""
    trim: dict[str, Any] | None = None
    """The folded ``photo_state.trim`` of the video."""
    highlight: Any = None
    """The ``HighlightSpan`` the video's ``video_highlights`` row reads as."""
    created_ok: bool = True
    """Whether the library's created rules keep the video (a person rule leaves it out when false)."""
    calls: list[str] = field(default_factory=list)
    point_args: dict[str, Any] = field(default_factory=dict)
    poster_t_s: float | None = None
    """The second the analysis cut the poster from (``library_videos.poster_t_s``); null until it made one."""


def install(monkeypatch: pytest.MonkeyPatch, world: World) -> World:
    """Replace the reads of the detail and track services by ``world``."""
    from src.db.repos import (
        library_video_reads as reads,
        video_dispatch_reads as dispatch_reads,
        video_highlight_reads,
        video_object_reads,
        video_trim_reads,
    )
    from src.services.library.video import captions, detail, highlights, objects, track

    async def video_by_image_id(*_a: Any) -> dict[str, Any] | None:
        world.calls.append('video')
        return world.video

    async def embedded_tracks(*_a: Any) -> list[dict[str, Any]]:
        world.calls.append('embedded')
        return world.embedded

    async def covering_tracks(*_a: Any, **_k: Any) -> list[dict[str, Any]]:
        world.calls.append('covering')
        return world.covering

    async def track_points(*_a: Any, **kwargs: Any) -> list[dict[str, Any]]:
        world.calls.append('points')
        world.point_args = kwargs
        return world.points

    async def library_scope(*_a: Any, **_k: Any) -> Any:
        world.calls.append('scope')
        return SimpleNamespace(location_policy=world.policy)

    async def analysis_row(*_a: Any) -> Any:
        return dispatch_reads.AnalysisRow(None, None, 600.0, 'pending', None, world.poster_t_s)

    async def visible_photo_keys(_session: Any, _project: Any, keys: Any) -> list[int]:
        world.calls.append('view')
        return list(keys) if world.in_view else []

    async def tracks_of_video(*_a: Any) -> list[Any]:
        world.calls.append('objects')
        return world.object_tracks

    async def trim_of(*_a: Any) -> dict[str, Any] | None:
        return world.trim

    async def spans_of(_s: Any, _p: Any, keys: Any) -> dict[int, Any]:
        return {} if world.highlight is None else dict.fromkeys(keys, world.highlight)

    async def created_photo_keys(_s: Any, _scope: Any, keys: Any) -> list[int]:
        world.calls.append('created')
        return list(keys) if world.created_ok else []

    monkeypatch.setattr(video_trim_reads, 'trim_of', trim_of)
    monkeypatch.setattr(video_highlight_reads, 'spans_of', spans_of)
    monkeypatch.setattr(highlights, 'created_photo_keys', created_photo_keys)
    monkeypatch.setattr(objects, 'visible_photo_keys', visible_photo_keys)
    monkeypatch.setattr(video_object_reads, 'tracks_of_video', tracks_of_video)

    async def tracks_of(*_a: Any, min_cues: int) -> list[Any]:
        return [r for r in world.captions if r.cue_count >= min_cues]

    monkeypatch.setattr(captions.repo, 'tracks_of', tracks_of)

    async def read_transcript(*_a: Any) -> Any:
        from src.schemas.curation.library_video_analysis import VideoTranscript

        return VideoTranscript(state='off', words='Transcripts are off for this library.')

    monkeypatch.setattr(detail, 'read_transcript', read_transcript)
    monkeypatch.setattr(detail.dispatch_reads, 'analysis_row', analysis_row)
    monkeypatch.setattr(reads, 'video_by_image_id', video_by_image_id)
    monkeypatch.setattr(reads, 'embedded_tracks', embedded_tracks)
    monkeypatch.setattr(reads, 'covering_tracks', covering_tracks)
    monkeypatch.setattr(reads, 'track_points', track_points)
    monkeypatch.setattr(track, 'library_scope', library_scope)
    monkeypatch.setattr(detail, 'library_scope', library_scope)
    return world
