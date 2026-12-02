"""The analysis copy (``services/library/video/analysis_copy.py``): the ffmpeg arguments of the progressive
H.264 file the video engine reads when NVDEC cannot decode the original, and what the job does after it."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.domain.video_codec import VideoFacts
from src.services.library.video import analysis_copy, ffmpeg


def facts(**kw: object) -> VideoFacts:
    base: dict[str, object] = {
        'container': 'mov', 'codec': 'apch', 'codec_string': 'apch', 'audio_codec': 'aac',
        'bit_depth': 10, 'transfer': None, 'width': 3840, 'height': 2160, 'rotation_deg': 0,
        'frame_rate': 30.0, 'size_bytes': 10**9, 'duration_s': 60.0,
    }  # fmt: skip
    return VideoFacts(**{**base, **kw})  # type: ignore[arg-type]


def argv(f: VideoFacts, *, nvdec: bool = True) -> list[str]:
    return analysis_copy.analysis_argv(
        f, Path('/data/source/a.mov'), Path('/data/store/a.part'), nvdec=nvdec
    )


def test_the_copy_is_one_progressive_h264_file_with_no_sound_and_the_index_in_front() -> None:
    args = argv(facts())
    assert args[args.index('-c:v') + 1] == 'h264_nvenc'
    assert '-an' in args
    assert args[args.index('-movflags') + 1] == '+faststart'
    assert args[-3:] == ['-f', 'mp4', '/data/store/a.part']
    assert args[args.index('-g') + 1] == analysis_copy.GOP


def test_prores_is_decoded_on_the_host_and_uploaded_never_on_nvdec() -> None:
    assert '-hwaccel' not in argv(facts())
    h264 = facts(codec='avc1', codec_string='avc1.640028', bit_depth=8)
    assert '-hwaccel' in argv(h264)
    assert '-hwaccel' not in argv(h264, nvdec=False)


def test_a_quarter_turn_is_applied_to_the_pixels_and_the_display_matrix_neutralised() -> None:
    args = argv(facts(rotation_deg=90))
    assert '-display_rotation' in args
    assert 'transpose_cuda=dir=clock' in args[args.index('-vf') + 1]


def test_a_file_the_scan_did_not_name_a_container_for_is_refused() -> None:
    with pytest.raises(ffmpeg.InputRefusedError):
        argv(facts(container=None))
