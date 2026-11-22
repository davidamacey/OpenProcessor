"""The encoder self-test reports what really works, and every step is bounded."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.services.library.video import encoder_check, ffmpeg


class FakeRunner:
    """Stands in for ``ffmpeg.run``: succeeds unless the argv names a step in ``failing``."""

    def __init__(self, failing: set[str] | None = None) -> None:
        self.failing = failing or set()
        self.calls: list[tuple[list[str], float]] = []

    def __call__(self, argv: list[str], *, timeout_s: float, **_: object) -> ffmpeg.RunResult:
        self.calls.append((argv, timeout_s))
        step = 'version' if argv == ['-version'] else 'decode' if '-hwaccel' in argv else 'encode'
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
    assert [timeout for _, timeout in runner.calls] == [encoder_check.STEP_TIMEOUT_S] * 3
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


def test_a_missing_ffmpeg_gives_all_false(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(argv: list[str], *, timeout_s: float, **_: object) -> ffmpeg.RunResult:
        raise ffmpeg.FfmpegUnavailableError('not installed')

    monkeypatch.setattr(ffmpeg, 'run', missing)
    assert encoder_check.self_test() == {'ffmpeg': '', 'nvenc': False, 'nvdec': False}
