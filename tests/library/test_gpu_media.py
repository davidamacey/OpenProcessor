"""``services/library/video/gpu_media.py``: the decode and encode argument families and the fallback decision.

A CPU path is chosen only for a reason that is named: no NVDEC or NVENC proven on the worker, a stream the card cannot
decode, an encoder session that would not open. Docs: NVIDIA "Using FFmpeg with NVIDIA GPU Hardware Acceleration"
(``-hwaccel cuda``, ``-hwaccel_output_format cuda``, ``-rc vbr -cq``), NVIDIA "Video Encode and Decode GPU Support
Matrix" (no 4:2:2 or ProRes on the Ampere NVDEC).
"""

from __future__ import annotations

from typing import Any

import pytest
from prometheus_client import REGISTRY

from src.domain.video_codec import VideoFacts
from src.services.library.video import gpu_media


def facts(**over: Any) -> VideoFacts:
    values: dict[str, Any] = {
        'container': 'mov', 'codec': 'avc1', 'codec_string': 'avc1.640028', 'audio_codec': 'aac',
        'bit_depth': 8, 'transfer': None, 'width': 1920, 'height': 1080, 'rotation_deg': 0,
        'frame_rate': 30.0, 'size_bytes': 10**8, 'duration_s': 60.0,
    }  # fmt: skip
    values.update(over)
    return VideoFacts(**values)


def _count(stage: str, reason: str) -> float:
    return (
        REGISTRY.get_sample_value('op_media_cpu_fallback_total', {'stage': stage, 'reason': reason})
        or 0.0
    )


def test_the_nvenc_family_is_one_preset_with_a_constant_quality_target_under_a_bounded_rate() -> (
    None
):
    assert gpu_media.nvenc_args(cq=23, maxrate=12_000_000, bufsize=24_000_000) == [
        '-c:v', 'h264_nvenc', '-preset', 'p5', '-profile:v', 'high',
        '-rc', 'vbr', '-cq', '23', '-maxrate', '12000000', '-bufsize', '24000000',
    ]  # fmt: skip
    assert '-b:v' not in gpu_media.render_args(
        'hardware'
    )  # `-b:v 0` made the card refuse the session


def test_the_cpu_encoder_exists_only_as_the_named_fallback() -> None:
    assert gpu_media.render_args('cpu') == ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20']
    assert gpu_media.render_args('hardware')[:2] == ['-c:v', 'h264_nvenc']


def test_a_stream_the_card_takes_is_decoded_on_nvdec_with_the_frames_on_the_card() -> None:
    plan = gpu_media.plan_decode(facts(), True)
    assert (plan.decoder, plan.reason) == ('hardware', None)
    assert plan.options == ('-hwaccel', 'cuda', '-hwaccel_output_format', 'cuda')


def test_a_cpu_filter_graph_gets_its_frames_copied_back_instead() -> None:
    plan = gpu_media.plan_decode(facts(), True, frames='system')
    assert plan.options == ('-hwaccel', 'cuda')


def test_a_worker_with_no_proven_nvdec_decodes_on_the_cpu_for_that_reason() -> None:
    plan = gpu_media.plan_decode(facts(), False)
    assert (plan.decoder, plan.reason, plan.options) == ('cpu', 'no_nvdec', ())


@pytest.mark.parametrize(
    'over',
    [
        {'codec': 'apch', 'codec_string': 'apch'},  # ProRes
        {'codec_string': 'avc1.7A001F'},  # H.264 High 4:2:2
        {'bit_depth': 10, 'codec_string': 'avc1.6E001F'},  # H.264 High 10
        {'codec': 'hvc1', 'codec_string': 'hvc1.4.10.L93'},  # HEVC range extensions
        {'codec_string': None},
    ],
)
def test_a_stream_the_card_cannot_decode_is_a_cpu_decode_for_that_reason(
    over: dict[str, Any],
) -> None:
    plan = gpu_media.plan_decode(facts(**over), True)
    assert (plan.decoder, plan.reason, plan.options) == ('cpu', 'codec_not_decodable', ())


def test_the_missing_nvdec_is_named_before_the_codec() -> None:
    assert (
        gpu_media.plan_decode(facts(codec='apch', codec_string='apch'), False).reason == 'no_nvdec'
    )


def test_an_encoder_session_that_would_not_open_is_its_own_reason() -> None:
    assert gpu_media.encoder_used('hardware', 'hardware') == gpu_media.NVENC_ONLY
    assert gpu_media.encoder_used('hardware', 'cpu').reason == 'nvenc_open_failed'
    assert gpu_media.encoder_used('cpu', 'cpu').reason == 'no_nvenc'


def test_a_job_with_several_inputs_reports_the_first_software_decode() -> None:
    card = gpu_media.plan_decode(facts(), True)
    soft = gpu_media.plan_decode(facts(codec='apch', codec_string='apch'), True)
    assert gpu_media.summarise([None, card]) == card
    assert gpu_media.summarise([card, None, soft]) == soft
    assert gpu_media.summarise([None, None]) is None


def test_a_recorded_fallback_is_in_the_result_the_log_and_the_counter() -> None:
    before_decode = _count('decode', 'no_nvdec')
    before_encode = _count('encode', 'no_nvenc')
    found = gpu_media.record(
        'clip',
        encoder=gpu_media.encoder_used('cpu', 'cpu'),
        decode=gpu_media.plan_decode(facts(), False),
    )
    assert found == {
        'encoder': 'cpu',
        'decoder': 'cpu',
        'encoder_fallback': 'no_nvenc',
        'decoder_fallback': 'no_nvdec',
    }
    assert _count('decode', 'no_nvdec') == before_decode + 1
    assert _count('encode', 'no_nvenc') == before_encode + 1


def test_a_run_on_the_card_records_hardware_and_counts_nothing() -> None:
    before = {r: _count(s, r) for s, r in (('decode', 'no_nvdec'), ('encode', 'no_nvenc'))}
    found = gpu_media.record(
        'transcode', encoder=gpu_media.NVENC_ONLY, decode=gpu_media.plan_decode(facts(), True)
    )
    assert found == {
        'encoder': 'hardware',
        'decoder': 'hardware',
        'encoder_fallback': None,
        'decoder_fallback': None,
    }
    assert before == {r: _count(s, r) for s, r in (('decode', 'no_nvdec'), ('encode', 'no_nvenc'))}


def test_a_job_with_no_video_decode_records_none_for_it() -> None:
    found = gpu_media.record('render', encoder=gpu_media.NVENC_ONLY, decode=None)
    assert found['decoder'] is None
    assert found['decoder_fallback'] is None
