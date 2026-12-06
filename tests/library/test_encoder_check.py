"""The encoder self-test reports what really works, and every step is bounded."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from src.services.library.video import encoder_check, ffmpeg, transcode


if TYPE_CHECKING:
    from src.domain.video_codec import VideoFacts


class FakeRunner:
    """Stands in for ``ffmpeg.run``: succeeds unless the argv names a step in ``failing``."""

    def __init__(self, failing: set[str] | None = None) -> None:
        self.failing = failing or set()
        self.calls: list[tuple[list[str], float]] = []

    def __call__(self, argv: list[str], *, timeout_s: float, **_: object) -> ffmpeg.RunResult:
        self.calls.append((argv, timeout_s))
        step = (
            'version'
            if argv == ['-version']
            else 'decode'
            if '-hwaccel' in argv
            else 'warm'
            if '-vf' in argv
            else 'encode'
        )
        if step == 'encode' and step not in self.failing:
            Path(argv[-1]).write_bytes(b'mp4')
        failed = step in self.failing
        return ffmpeg.RunResult(
            1 if failed else 0, 'boom' if failed else '', False, False, 'ffmpeg version 7.1'
        )


@pytest.fixture
def runner(monkeypatch: pytest.MonkeyPatch) -> FakeRunner:
    fake = FakeRunner()
    monkeypatch.setattr(ffmpeg, 'run', fake)
    return fake


def test_every_step_works(runner: FakeRunner) -> None:
    assert encoder_check.self_test() == {
        'ffmpeg': 'ffmpeg version 7.1',
        'nvenc': True,
        'nvdec': True,
    }


def test_a_failed_encode_gives_nvenc_false_and_skips_the_decode(runner: FakeRunner) -> None:
    runner.failing = {'encode'}
    found = encoder_check.self_test()
    assert found['nvenc'] is False
    assert found['nvdec'] is False
    assert not [argv for argv, _ in runner.calls if '-hwaccel' in argv]


def test_a_failed_decode_alone_gives_nvenc_true_and_nvdec_false(runner: FakeRunner) -> None:
    runner.failing = {'decode'}
    found = encoder_check.self_test()
    assert found['nvenc'] is True
    assert found['nvdec'] is False


def test_an_encode_that_exits_zero_but_writes_nothing_is_not_nvenc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        ffmpeg, 'run', lambda argv, *, timeout_s, **_: ffmpeg.RunResult(0, '', False, False, 'v')
    )
    assert encoder_check.self_test()['nvenc'] is False


def test_each_step_is_bounded_and_the_decode_goes_through_input_args(runner: FakeRunner) -> None:
    encoder_check.self_test()
    timeouts = [timeout for _, timeout in runner.calls]
    assert timeouts[:3] == [encoder_check.STEP_TIMEOUT_S] * 3
    assert encoder_check.STEP_TIMEOUT_S <= 20
    decode = next(argv for argv, _ in runner.calls if '-hwaccel' in argv)
    assert decode[decode.index('-protocol_whitelist') : decode.index('-i') + 1] == [
        '-protocol_whitelist',
        'file',
        '-f',
        'mov',
        '-i',
    ]
    encode = next(argv for argv, _ in runner.calls if 'h264_nvenc' in argv)
    assert 'lavfi' in encode  # the one input that is not a file


def _warm_calls(runner: FakeRunner) -> list[tuple[list[str], float]]:
    return [call for call in runner.calls if '-vf' in call[0] and '-hwaccel' not in call[0]]


def test_the_warm_up_runs_the_products_own_filter_chain(
    runner: FakeRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: list[str] = []
    real = transcode.video_filter

    def spy(facts: VideoFacts, *, hardware_decode: bool) -> str:
        chain = real(facts, hardware_decode=hardware_decode)
        built.append(chain)
        return chain

    monkeypatch.setattr(transcode, 'video_filter', spy)
    encoder_check.self_test()
    chains = [argv[argv.index('-vf') + 1] for argv, _ in _warm_calls(runner)]
    assert chains
    assert chains == built
    joined = ','.join(chains)
    for kernel in ('hwupload_cuda', 'transpose_cuda', 'tonemap_cuda', 'scale_cuda'):
        assert kernel in joined
    assert 'format=p010le' in joined
    assert 'format=nv12' in joined  # both upload paths: 10-bit HDR and 8-bit SDR


def test_the_warm_up_is_bounded_and_runs_one_frame(runner: FakeRunner) -> None:
    encoder_check.self_test()
    warm = _warm_calls(runner)
    assert warm
    for argv, timeout in warm:
        assert timeout == encoder_check.WARM_TIMEOUT_S
        assert argv[argv.index('-frames:v') + 1] == '1'
    assert encoder_check.WARM_TIMEOUT_S <= 60


@pytest.mark.parametrize('failure', ['boom', 'timeout'])
def test_a_failed_warm_up_keeps_the_capability(
    runner: FakeRunner, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    if failure == 'boom':
        runner.failing = {'warm'}
    else:

        def slow(argv: list[str], *, timeout_s: float, **kw: object) -> ffmpeg.RunResult:
            if '-vf' in argv and '-hwaccel' not in argv:
                return ffmpeg.RunResult(-9, 'killed', True, False, '')
            return runner(argv, timeout_s=timeout_s, **kw)

        monkeypatch.setattr(ffmpeg, 'run', slow)
    assert encoder_check.self_test() == {
        'ffmpeg': 'ffmpeg version 7.1',
        'nvenc': True,
        'nvdec': True,
    }


def test_no_warm_up_when_the_encoder_does_not_open(runner: FakeRunner) -> None:
    runner.failing = {'encode'}
    encoder_check.self_test()
    assert not _warm_calls(runner)


def test_a_missing_ffmpeg_gives_all_false(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(argv: list[str], *, timeout_s: float, **_: object) -> ffmpeg.RunResult:
        raise ffmpeg.FfmpegUnavailableError('not installed')

    monkeypatch.setattr(ffmpeg, 'run', missing)
    assert encoder_check.self_test() == {'ffmpeg': '', 'nvenc': False, 'nvdec': False}


def test_the_encode_probe_uses_the_renders_real_encoder_arguments_at_1080p(
    runner: FakeRunner,
) -> None:
    from src.services.library.render.ffmpeg_graph import PRESET_SIZE
    from src.services.library.video.gpu_media import render_args

    encoder_check.self_test()
    encode = next(argv for argv, _ in runner.calls if 'h264_nvenc' in argv and '-vf' not in argv)
    start = encode.index('-c:v')
    assert encode[start : start + len(render_args('hardware'))] == render_args('hardware')
    assert encode[encode.index('-pix_fmt') + 1] == 'yuv420p'
    width, height = PRESET_SIZE['landscape_1080p']
    assert f'size={width}x{height}' in encode[encode.index('-i') + 1]


def test_the_decode_probe_is_the_transcodes_own_nvdec_decode_through_a_cuda_filter(
    runner: FakeRunner,
) -> None:
    encoder_check.self_test()
    decode = next(argv for argv, _ in runner.calls if '-hwaccel' in argv)
    assert decode[:4] == ['-hwaccel', 'cuda', '-hwaccel_output_format', 'cuda']
    assert decode[decode.index('-vf') + 1] == 'scale_cuda=format=yuv420p'
