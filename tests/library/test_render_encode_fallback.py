"""A render whose hardware encode fails is encoded again on the CPU (chapter 14, lane c14-render).

Live finding on build w26: every render failed with ``unsupported_input`` because NVENC could not open
(``Could not open encoder before EOF``, ``-22 Invalid argument``, the same text the worker's own warm-up
logs) and ffmpeg's words did not match any encoder marker, so the CPU retry never ran. FFmpeg itself is
faked here; the arguments are the real ones of ``ffmpeg_graph`` for a timeline with a clip.
"""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.clients.hardened_child import RunResult
from src.domain.job_failure import JobFailedError
from src.services.library.render import ffmpeg_graph as g, render_job


FULL = (0.0, 0.0, 1.0, 1.0)
NVENC_OPEN = (
    '[vost#0:0/h264_nvenc @ 0x1] [enc:h264_nvenc @ 0x2] Could not open encoder before EOF\n'
    '[vost#0:0/h264_nvenc @ 0x1] Task finished with error code: -22 (Invalid argument)\n'
)


def _graph() -> g.BuiltGraph:
    still = g.ShotInput('/p/a.png', 0.0, 2.0, 'cut', 0.0, FULL, FULL, 16 / 9, FULL)
    clip = g.ShotInput(
        '/v/v.mp4',
        2.0,
        3.0,
        'cut',
        0.0,
        FULL,
        FULL,
        16 / 9,
        FULL,
        clip=g.ClipInput(1.0, 4.0, True),
    )
    return g.build_graph(preset='landscape_1080p', fps=30, shots=[still, clip])


def _failed(stderr: str, returncode: int = 234) -> RunResult:
    return RunResult(returncode, stderr, False, False)


def _ctx(cancelled: bool = False) -> Any:
    async def progress(*_args: Any, **_kwargs: Any) -> None:
        return None

    return SimpleNamespace(job_id=uuid.uuid4(), progress=progress, cancelled=lambda: cancelled)


def _encode(
    monkeypatch: pytest.MonkeyPatch, runs: list[RunResult], encoder: g.Encoder = 'hardware'
) -> tuple[g.Encoder | JobFailedError, list[list[str]]]:
    seen: list[list[str]] = []

    def fake_run(argv: list[str], **_kwargs: Any) -> RunResult:
        seen.append(argv)
        return runs[len(seen) - 1]

    monkeypatch.setattr(render_job.ffmpeg, 'run', fake_run)
    try:
        used = asyncio.run(
            render_job._encode(_ctx(), _graph(), Path('/w/g.txt'), Path('/o.mp4'), encoder)
        )
    except JobFailedError as failed:
        return failed, seen
    return used, seen


def test_a_hardware_encode_that_cannot_open_is_encoded_again_on_the_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    used, seen = _encode(monkeypatch, [_failed(NVENC_OPEN), RunResult(0, '', False, False)])
    assert used == 'cpu'
    assert 'h264_nvenc' in seen[0]
    assert 'libx264' in seen[1]
    assert 'h264_nvenc' not in seen[1]
    # the same inputs, clip included, are given to both runs
    assert (
        seen[0][: seen[0].index('-/filter_complex')] == seen[1][: seen[1].index('-/filter_complex')]
    )
    assert '/v/v.mp4' in seen[1]


def test_when_the_cpu_fails_too_its_reason_is_the_one_stored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failed, seen = _encode(
        monkeypatch,
        [_failed(NVENC_OPEN), _failed('/v/v.mp4: Invalid data found when processing input')],
    )
    assert isinstance(failed, JobFailedError)
    assert failed.code == 'unsupported_input'
    assert len(seen) == 2


@pytest.mark.parametrize(
    'stderr',
    [
        '[fc#0 @ 0x1] Error initializing complex filters: Invalid argument\n',
        '[Parsed_xfade_5 @ 0x1] Impossible to convert between the formats supported by the filter\n',
        '[vf#0:0 @ 0x1] Error reinitializing filters!\n',
    ],
)
def test_a_failure_of_the_filter_graph_is_not_blamed_on_a_picture(
    monkeypatch: pytest.MonkeyPatch, stderr: str
) -> None:
    failed, _seen = _encode(monkeypatch, [_failed(stderr)], encoder='cpu')
    assert isinstance(failed, JobFailedError)
    assert failed.code == 'filter_failed'
    assert 'FFmpeg can read' not in str(failed)


@pytest.mark.parametrize(
    'stderr', ['Error writing trailer: No space left on device', 'x.mp4: Permission denied']
)
def test_a_failure_the_cpu_cannot_cure_is_not_retried(
    monkeypatch: pytest.MonkeyPatch, stderr: str
) -> None:
    failed, seen = _encode(monkeypatch, [_failed(stderr)])
    assert isinstance(failed, JobFailedError)
    assert len(seen) == 1


def test_a_cpu_render_runs_once(monkeypatch: pytest.MonkeyPatch) -> None:
    failed, seen = _encode(monkeypatch, [_failed(NVENC_OPEN)], encoder='cpu')
    assert isinstance(failed, JobFailedError)
    assert len(seen) == 1
