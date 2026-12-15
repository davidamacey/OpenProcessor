"""The hover preview (``services/library/video/preview_copy.py``, ``transcode.preview_argv``): a short, silent, small
H.264 clip from the start of the video's highlight, else one third in.

Sources: ffmpeg's ``-ss`` and ``-t`` (<https://ffmpeg.org/ffmpeg.html#Main-options>: ``-ss position (input/output)``
before ``-i`` seeks the input; ``-t duration (input/output)`` on the output stops it after ``duration``), Jellyfin's
``EncodingHelper.cs`` NVIDIA chain for the tone map. The job's database half is the wave run.
"""

from __future__ import annotations

import contextlib
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

from src.domain import video_keys
from src.domain.video_codec import PREVIEW_LONG_SIDE_PX, PREVIEW_SECONDS, VideoFacts, preview_size
from src.services.library.video import ffmpeg, preview_copy, transcode
from tests._fake_args import fake_job_context


if TYPE_CHECKING:
    from src.db.repos.video_playables import JobPlayable
    from src.services.library.video.job_common import Store


def facts(**overrides: Any) -> VideoFacts:
    values: dict[str, Any] = {
        'container': 'mov', 'codec': 'hvc1', 'codec_string': 'hvc1.1.6.L153.B0',
        'audio_codec': 'mp4a.40.2', 'bit_depth': 8, 'transfer': 'sdr', 'width': 3840,
        'height': 2160, 'rotation_deg': 0, 'frame_rate': 29.97, 'size_bytes': 10**9,
        'duration_s': 120.0,
    }  # fmt: skip
    values.update(overrides)
    return VideoFacts(**values)


SRC = Path('/data/source/a.mov')
DST = Path('/data/store/x/preview-1/preview.mp4.part')


def argv_of(f: VideoFacts, *, nvdec: bool = True, start_s: float = 40.0) -> list[str]:
    return transcode.preview_argv(f, SRC, DST, nvdec=nvdec, start_s=start_s)


def value(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


def chain(argv: list[str]) -> list[str]:
    return value(argv, '-vf').split(',')


# --- the size --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('width', 'height', 'rotation', 'expected'),
    [
        (3840, 2160, 0, (480, 270)),
        (2160, 3840, 0, (270, 480)),
        (3840, 2160, 90, (270, 480)),  # the display size is rotated: the long side is the height
        (320, 240, 0, (320, 240)),  # never enlarged
        (1001, 1001, 0, (480, 480)),
    ],
)
def test_the_preview_is_480_on_the_long_side_in_even_numbers_and_never_enlarged(
    width: int, height: int, rotation: int, expected: tuple[int, int]
) -> None:
    got = preview_size(facts(width=width, height=height, rotation_deg=rotation))
    assert got == expected
    assert max(got) <= PREVIEW_LONG_SIDE_PX
    assert got[0] % 2 == got[1] % 2 == 0


def test_an_unknown_size_has_no_preview_size() -> None:
    assert preview_size(facts(width=None)) is None


# --- the argv --------------------------------------------------------------------------------


def test_the_preview_is_six_silent_seconds_of_h264_from_the_gpu_encoder() -> None:
    argv = argv_of(facts())
    assert value(argv, '-t') == str(PREVIEW_SECONDS) == '6'
    assert '-an' in argv
    assert '0:a:0?' not in argv
    assert value(argv, '-c:v') == 'h264_nvenc'
    assert argv[-3:] == ['-f', 'mp4', str(DST)]
    assert value(argv, '-movflags') == '+faststart'


def test_the_seek_comes_before_the_input_and_the_length_after_it() -> None:
    argv = argv_of(facts(), start_s=40.0)
    assert value(argv, '-ss') == '40.000'
    assert argv.index('-ss') < argv.index('-i') < argv.index('-t')


def test_the_scale_is_the_preview_size_on_the_card() -> None:
    scale = next(f for f in chain(argv_of(facts())) if f.startswith('scale_cuda'))
    assert scale == 'scale_cuda=w=480:h=270:format=yuv420p'


def test_a_quarter_turn_is_applied_to_the_pixels_before_the_scale() -> None:
    argv = argv_of(facts(rotation_deg=90))
    names = [f.split('=')[0] for f in chain(argv)]
    assert names.index('transpose_cuda') < names.index('scale_cuda')
    assert 'scale_cuda=w=270:h=480:format=yuv420p' in chain(argv)
    assert '-display_rotation' in argv


def test_an_hdr_source_is_tone_mapped_and_tagged_bt709_like_the_transcode() -> None:
    argv = argv_of(facts(bit_depth=10, transfer='hlg'))
    steps = chain(argv)
    names = [f.split('=')[0] for f in steps]
    assert names.index('tonemap_cuda') < names.index('scale_cuda')
    assert steps[0] == (
        'setparams=color_primaries=bt2020:color_trc=arib-std-b67:colorspace=bt2020nc'
    )
    assert (
        'tonemap_cuda=format=yuv420p:p=bt709:t=bt709:m=bt709:tonemap=bt2390:peak=100:desat=0'
        in steps
    )
    sdr = chain(argv_of(facts()))
    assert sdr[0] == 'setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709'
    assert 'tonemap_cuda' not in ','.join(sdr)


def test_the_input_is_the_hardened_one_and_a_stream_nvdec_lacks_is_decoded_on_the_host() -> None:
    argv = argv_of(facts())
    assert argv[argv.index('-protocol_whitelist') : argv.index('-i') + 2] == [
        '-protocol_whitelist', 'file', '-f', 'mov', '-i', str(SRC),
    ]  # fmt: skip
    assert '-hwaccel' in argv
    assert '-hwaccel' not in argv_of(facts(codec='apch', codec_string='apch', bit_depth=10))
    assert '-hwaccel' not in argv_of(facts(), nvdec=False)


def test_a_file_the_scan_named_no_container_for_is_refused() -> None:
    with pytest.raises(ffmpeg.InputRefusedError):
        argv_of(facts(container=None))


# --- where it starts -------------------------------------------------------------------------


def test_the_preview_starts_at_the_highlight_else_one_third_in() -> None:
    f = facts(duration_s=120.0)
    assert preview_copy.preview_start(f, 55.5) == 55.5
    assert preview_copy.preview_start(f, None) == 40.0


def test_a_highlight_near_the_end_is_moved_back_so_the_preview_keeps_its_length() -> None:
    assert preview_copy.preview_start(facts(duration_s=120.0), 118.0) == 114.0


def test_a_video_shorter_than_the_preview_starts_at_zero() -> None:
    assert preview_copy.preview_start(facts(duration_s=4.0), None) == 0.0
    assert preview_copy.preview_start(facts(duration_s=4.0), 3.0) == 0.0


# --- the job ---------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_job_writes_the_preview_file_from_the_highlight_and_reports_its_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    @contextlib.asynccontextmanager
    async def session() -> Any:
        yield 'session'

    async def start_of(_session: Any, _project: Any, photo_key: int) -> float | None:
        seen['photo_key'] = photo_key
        return 70.0

    async def nvdec(_ctx: Any) -> bool:
        return True

    async def write_mp4(_ctx: Any, _playable: Any, _store: Any, _run: Any, **kw: Any) -> int:
        seen['final_key'] = kw['final_key']
        seen['argv'] = kw['argv_of'](SRC, DST)
        seen['timeout_s'] = kw['timeout_s']
        return 123_456

    ctx = SimpleNamespace(session=session, project_id='project')
    playable = SimpleNamespace(photo_key=9, facts=facts(duration_s=120.0))
    monkeypatch.setattr(preview_copy.video_highlight_reads, 'start_of', start_of)
    monkeypatch.setattr(preview_copy.transcode, 'nvdec_proven', nvdec)
    monkeypatch.setattr(preview_copy.mp4_copy, 'write_mp4', write_mp4)
    folder = video_keys.playable_folder(7, uuid.UUID(int=1), 'preview', 4)

    got = await preview_copy._convert(
        fake_job_context(ctx),
        cast('JobPlayable', playable),
        folder,
        cast('Store', object()),
        ffmpeg.run,
    )

    assert got == {
        'bytes': 123_456,
        'ready_s': 6,
        'encoder': 'hardware',
        'decoder': 'hardware',
        'encoder_fallback': None,
        'decoder_fallback': None,
    }
    assert seen['photo_key'] == 9
    assert seen['final_key'] == f'{folder}/preview.mp4'
    assert value(seen['argv'], '-ss') == '70.000'
    assert seen['timeout_s'] == preview_copy.TIMEOUT_S


@pytest.mark.asyncio
async def test_the_transcode_kind_hands_a_preview_to_its_own_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.tasks import library_video

    called: list[str] = []

    async def preview_run(ctx: Any) -> dict[str, Any]:
        called.append('preview')
        return {}

    async def transcode_run(ctx: Any) -> dict[str, Any]:
        called.append('transcode')
        return {}

    monkeypatch.setattr(library_video.preview_copy, 'run', preview_run)
    monkeypatch.setattr(library_video.transcode, 'run', transcode_run)
    for mode in ('preview', 'transcode'):
        await library_video._transcode(fake_job_context(SimpleNamespace(params={'mode': mode})))
    assert called == ['preview', 'transcode']
