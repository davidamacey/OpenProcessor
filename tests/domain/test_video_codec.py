"""The codec rules of "a video on the map": labels, display size, what needs a remux, what the player tests.

Codec strings: RFC 6381 section 3; ISO/IEC 14496-15 Annex E (`hev1` and `hvc1` differ only in the
sample entry). Probe members: W3C Media Capabilities `VideoConfiguration`.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from src.domain.video_codec import (
    BROWSER_AUDIO,
    VideoFacts,
    codec_label,
    display_size,
    needs_remux,
    probe_specs,
)


HEVC = 'hvc1.2.4.L153.B0'
FACTS = VideoFacts(
    container='mp4',
    codec='hvc1',
    codec_string=HEVC,
    audio_codec='mp4a.40.2',
    bit_depth=8,
    transfer='sdr',
    width=3840,
    height=2160,
    rotation_deg=0,
    frame_rate=29.97,
    size_bytes=450_000_000,
    duration_s=100.0,
)


def _facts(**changes: object) -> VideoFacts:
    return replace(FACTS, **changes)  # type: ignore[arg-type]


def _spec(facts: VideoFacts, key: str, transcode_on: bool = True):
    return next((s for s in probe_specs(facts, transcode_on) if s.key == key), None)


# --- labels -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('changes', 'label'),
    [
        ({'codec': 'avc1', 'codec_string': 'avc1.640028'}, 'H.264'),
        ({}, 'HEVC (H.265)'),
        ({'codec': 'hev1', 'codec_string': 'hev1.2.4.L153.B0'}, 'HEVC (H.265)'),
        ({'bit_depth': 10, 'transfer': 'hlg'}, 'HEVC (H.265), 10-bit HDR'),
        ({'bit_depth': 10, 'transfer': 'sdr'}, 'HEVC (H.265), 10-bit'),
        ({'codec': 'av01', 'codec_string': None}, 'AV1'),
        ({'codec': 'vp09', 'codec_string': None}, 'VP9'),
        ({'codec': 'apch', 'codec_string': None, 'bit_depth': None}, 'Apple ProRes'),
        ({'codec': 'mp4v', 'codec_string': None}, 'mp4v'),
        ({'codec': None, 'codec_string': None}, None),
    ],
)
def test_the_label_is_served_words_or_the_code_as_read(changes: dict, label: str | None) -> None:
    assert codec_label(_facts(**changes)) == label


# --- display size -------------------------------------------------------------------


@pytest.mark.parametrize(
    ('rotation', 'size'),
    [(0, (3840, 2160)), (90, (2160, 3840)), (180, (3840, 2160)), (270, (2160, 3840))],
)
def test_display_size_swaps_for_a_quarter_turn(rotation: int, size: tuple[int, int]) -> None:
    assert display_size(_facts(rotation_deg=rotation)) == size


def test_display_size_is_unknown_without_a_coded_size() -> None:
    assert display_size(_facts(width=None)) is None


# --- what needs a remux -------------------------------------------------------------


def test_the_browser_audio_is_the_mp4_strings_a_browser_decodes() -> None:
    assert {
        'mp4a.40.2',
        'mp4a.40.5',
        'mp4a.40.29',
        'mp4a.6B',
        'mp4a.69',
        'opus',
        'flac',
    } == BROWSER_AUDIO


@pytest.mark.parametrize(
    ('changes', 'expected'),
    [
        ({}, False),
        ({'codec': 'hev1', 'codec_string': 'hev1.2.4.L153.B0'}, True),
        ({'codec': 'hev1', 'codec_string': None}, True),
        ({'audio_codec': 'lpcm'}, True),
        ({'audio_codec': 'sowt'}, True),
        ({'audio_codec': 'ac-3'}, True),
        ({'audio_codec': None}, False),
        ({'container': 'mov'}, True),
        ({'container': '3gp'}, False),
        ({'codec': 'apch', 'codec_string': None, 'container': 'mov', 'audio_codec': 'lpcm'}, False),
        ({'codec': 'mp4v', 'codec_string': None, 'audio_codec': 'lpcm'}, False),
        ({'codec': 'avc1', 'codec_string': 'avc1.640028', 'container': 'mov'}, True),
        ({'codec': 'av01', 'codec_string': 'av01.0.08M.08', 'audio_codec': 'opus'}, False),
    ],
)
def test_needs_remux(changes: dict, expected: bool) -> None:
    assert needs_remux(_facts(**changes)) is expected


# --- the original -------------------------------------------------------------------


def test_the_original_carries_the_stored_codec_string_and_the_audio() -> None:
    spec = _spec(FACTS, 'original')
    assert spec.mime == f'video/mp4; codecs="{HEVC}, mp4a.40.2"'
    assert (spec.alt_mime, spec.decoding_type) == (None, 'file')
    assert spec.audio is not None
    assert spec.audio.content_type == 'audio/mp4; codecs="mp4a.40.2"'


def test_a_silent_file_has_no_audio_part() -> None:
    spec = _spec(_facts(audio_codec=None), 'original')
    assert spec.mime == f'video/mp4; codecs="{HEVC}"'
    assert spec.audio is None


def test_a_3gp_file_is_tested_as_3gpp() -> None:
    spec = _spec(_facts(container='3gp', codec='avc1', codec_string='avc1.42E01E'), 'original')
    assert spec.mime == 'video/3gpp; codecs="avc1.42E01E, mp4a.40.2"'


def test_an_unknown_codec_string_is_never_guessed() -> None:
    facts = _facts(codec_string=None)
    spec = _spec(facts, 'original')
    assert (spec.mime, spec.video) == ('video/mp4', None)
    assert _spec(_facts(codec_string=None, container='3gp'), 'original').mime == 'video/3gpp'
    assert _spec(_facts(codec='hev1', codec_string=None), 'remux') is None


def test_the_video_part_is_the_media_capabilities_configuration() -> None:
    video = _spec(FACTS, 'original').video
    assert video is not None
    assert video.content_type == f'video/mp4; codecs="{HEVC}"'
    assert (video.width, video.height) == (3840, 2160)  # coded size, not display size
    assert video.bitrate == 36_000_000  # 450 MB * 8 / 100 s
    assert video.framerate == 29.97
    assert video.transfer_function == 'srgb'


def test_the_coded_size_is_not_rotated() -> None:
    video = _spec(_facts(rotation_deg=90), 'original').video
    assert (video.width, video.height) == (3840, 2160)


@pytest.mark.parametrize(
    ('transfer', 'function'), [('sdr', 'srgb'), ('hlg', 'hlg'), ('pq', 'pq'), (None, None)]
)
def test_the_transfer_function(transfer: str | None, function: str | None) -> None:
    assert _spec(_facts(transfer=transfer), 'original').video.transfer_function == function


@pytest.mark.parametrize(
    'changes',
    [
        {'frame_rate': None},
        {'width': None},
        {'size_bytes': None},
        {'duration_s': None},
        {'duration_s': 0},
    ],
)
def test_the_video_part_is_null_when_a_required_fact_is_unknown(changes: dict) -> None:
    spec = _spec(_facts(**changes), 'original')
    assert spec.video is None
    assert spec.mime == f'video/mp4; codecs="{HEVC}, mp4a.40.2"'


# --- the remux ----------------------------------------------------------------------


def test_no_remux_is_offered_for_a_file_that_needs_none() -> None:
    assert _spec(FACTS, 'remux') is None


def test_the_remux_retags_hev1_as_hvc1() -> None:
    facts = _facts(codec='hev1', codec_string='hev1.2.4.L153.B0')
    spec = _spec(facts, 'remux')
    assert spec.mime == 'video/mp4; codecs="hvc1.2.4.L153.B0, mp4a.40.2"'
    assert spec.decoding_type == 'file'
    assert spec.video.content_type == 'video/mp4; codecs="hvc1.2.4.L153.B0"'
    assert _spec(facts, 'original').mime.startswith('video/mp4; codecs="hev1.')


@pytest.mark.parametrize('audio', ['lpcm', 'sowt', 'ac-3'])
def test_the_remux_encodes_aac_for_audio_a_browser_cannot_decode(audio: str) -> None:
    spec = _spec(_facts(audio_codec=audio), 'remux')
    assert spec.mime == f'video/mp4; codecs="{HEVC}, mp4a.40.2"'
    assert spec.audio.content_type == 'audio/mp4; codecs="mp4a.40.2"'


def test_the_remux_keeps_a_browser_audio_and_a_silent_file_silent() -> None:
    mov = _facts(container='mov', audio_codec='opus')
    assert _spec(mov, 'remux').mime == f'video/mp4; codecs="{HEVC}, opus"'
    silent = _spec(_facts(container='mov', audio_codec=None), 'remux')
    assert silent.mime == f'video/mp4; codecs="{HEVC}"'
    assert silent.audio is None


def test_prores_is_never_remuxed() -> None:
    facts = _facts(codec='apch', codec_string=None, container='mov', audio_codec='lpcm')
    assert _spec(facts, 'remux') is None


# --- the transcode ------------------------------------------------------------------


def test_the_transcode_is_offered_only_when_on() -> None:
    assert _spec(FACTS, 'transcode', transcode_on=False) is None
    assert [s.key for s in probe_specs(FACTS, False)] == ['original']
    assert [s.key for s in probe_specs(FACTS, True)] == ['original', 'transcode']


def test_the_transcode_is_h264_hls_through_media_source() -> None:
    spec = _spec(FACTS, 'transcode')
    assert spec.mime == 'video/mp4; codecs="avc1.640028, mp4a.40.2"'
    assert spec.alt_mime == 'application/vnd.apple.mpegurl'
    assert spec.decoding_type == 'media-source'
    video = spec.video
    assert video.content_type == 'video/mp4; codecs="avc1.640028"'
    assert (video.width, video.height) == (1920, 1080)
    assert (video.bitrate, video.framerate, video.transfer_function) == (12_000_000, 29.97, 'srgb')


def test_the_transcode_keeps_the_display_aspect_and_an_even_size() -> None:
    portrait = _spec(_facts(rotation_deg=90), 'transcode').video
    assert (portrait.width, portrait.height) == (1080, 1920)
    odd = _spec(_facts(width=3000, height=1999), 'transcode').video
    assert (odd.width, odd.height) == (1620, 1080)
    assert odd.width % 2 == 0
    small_portrait = _spec(_facts(width=720, height=1280), 'transcode').video
    assert (small_portrait.width, small_portrait.height) == (720, 1280)
    small = _spec(_facts(width=640, height=360), 'transcode').video
    assert (small.width, small.height) == (640, 360)


def test_the_transcode_uses_thirty_frames_when_the_rate_is_unknown() -> None:
    assert _spec(_facts(frame_rate=None), 'transcode').video.framerate == 30.0


def test_the_transcode_has_no_video_part_without_a_coded_size() -> None:
    spec = _spec(_facts(width=None, height=None), 'transcode')
    assert spec.video is None
    assert spec.mime == 'video/mp4; codecs="avc1.640028, mp4a.40.2"'
