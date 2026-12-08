"""The two mappings of stream facts: a tracks read to ``VideoFacts`` and a stored row to ``VideoFacts``.

One table of reads is asserted through ``facts_of_streams`` and through the scan's ``video_row`` (which stores the
same facts for a video), so the scan and a Live clip's member row cannot read a file two ways.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import pytest

from src.domain.capture_metadata import CaptureMetadata
from src.domain.gps_track import AudioStreamFacts, FileTracks, StreamFacts, VideoStreamFacts
from src.domain.video_codec import FACT_COLUMNS, VideoFacts, facts_of_row, facts_of_streams
from src.services.library.metadata.scan import VideoRead, video_row


_HEVC = VideoStreamFacts('hvc1', 'hvc1.2.4.L153.B0', 10, 'pq')
_H264 = VideoStreamFacts('avc1', 'avc1.640028', 8, 'sdr')


def _streams(**kw: Any) -> StreamFacts:
    base: dict[str, Any] = {
        'duration_s': 3.0,
        'width': 1920,
        'height': 1080,
        'frame_rate': 30.0,
        'rotation_deg': 0,
        'container': 'mov',
        'start_offset_s': None,
        'video': _H264,
        'audio': AudioStreamFacts('mp4a', 'mp4a.40.2'),
    }
    return StreamFacts(**{**base, **kw})


READS = {
    'audio with a codec string': _streams(),
    'audio with only a fourcc': _streams(audio=AudioStreamFacts('sowt', None)),
    'no video stream': _streams(video=None),
    'no audio stream': _streams(audio=None),
    'a rotation': _streams(rotation_deg=90),
    'an HDR transfer': _streams(video=_HEVC),
}

EXPECTED = {
    'audio with a codec string': ('avc1', 'avc1.640028', 8, 'sdr', 'mp4a.40.2', 0),
    'audio with only a fourcc': ('avc1', 'avc1.640028', 8, 'sdr', 'sowt', 0),
    'no video stream': (None, None, None, None, 'mp4a.40.2', 0),
    'no audio stream': ('avc1', 'avc1.640028', 8, 'sdr', None, 0),
    'a rotation': ('avc1', 'avc1.640028', 8, 'sdr', 'mp4a.40.2', 90),
    'an HDR transfer': ('hvc1', 'hvc1.2.4.L153.B0', 10, 'pq', 'mp4a.40.2', 0),
}


def _tuple(facts: VideoFacts) -> tuple[Any, ...]:
    return (
        facts.codec,
        facts.codec_string,
        facts.bit_depth,
        facts.transfer,
        facts.audio_codec,
        facts.rotation_deg,
    )


@pytest.mark.parametrize('name', sorted(READS))
def test_a_tracks_read_becomes_the_facts_the_codec_rules_read(name: str) -> None:
    facts = facts_of_streams(READS[name], 4096)
    assert _tuple(facts) == EXPECTED[name]
    assert (facts.container, facts.width, facts.height) == ('mov', 1920, 1080)
    assert (facts.frame_rate, facts.duration_s, facts.size_bytes) == (30.0, 3.0, 4096)


@pytest.mark.parametrize('name', sorted(READS))
def test_the_scan_stores_a_video_row_of_the_same_facts(name: str) -> None:
    capture = CaptureMetadata(
        exif_status='ok', taken_local=None, offset_source='none', time_source='none'
    )
    read = VideoRead(capture, FileTracks(False, None, None, READS[name], ()))
    row = video_row('source/a.mov', 4096, read, 'store')
    assert {n: getattr(row, n) for n in FACT_COLUMNS} == asdict(facts_of_streams(READS[name], 4096))
    assert (
        row.codec,
        row.codec_string,
        row.bit_depth,
        row.transfer,
        row.audio_codec,
        row.rotation_deg,
    ) == (EXPECTED[name])


def test_a_stored_row_becomes_facts_by_the_one_list_of_names() -> None:
    row = {name: index for index, name in enumerate(FACT_COLUMNS)} | {'path': 'ignored'}
    facts = facts_of_row(row)
    assert asdict(facts) == {name: index for index, name in enumerate(FACT_COLUMNS)}
    assert len(FACT_COLUMNS) == 12
    assert {'size_bytes', 'duration_s', 'transfer', 'rotation_deg'} <= set(FACT_COLUMNS)
