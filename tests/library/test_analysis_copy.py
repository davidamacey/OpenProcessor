"""The analysis copy (``services/library/video/analysis_copy.py``): the ffmpeg arguments of the progressive
H.264 file the video engine reads when NVDEC cannot decode the original, and what the job does after it."""

from __future__ import annotations

import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

from src.domain import video_keys
from src.domain.job_failure import JobFailedError
from src.domain.video_codec import VideoFacts
from src.services.library.video import analysis_copy, ffmpeg
from tests._fake_args import fake_job_context


if TYPE_CHECKING:
    from src.db.repos.video_playables import JobPlayable
    from src.services.library.video.job_common import Store


def facts(**kw: Any) -> VideoFacts:
    base: dict[str, Any] = {
        'container': 'mov', 'codec': 'apch', 'codec_string': 'apch', 'audio_codec': 'aac',
        'bit_depth': 10, 'transfer': None, 'width': 3840, 'height': 2160, 'rotation_deg': 0,
        'frame_rate': 30.0, 'size_bytes': 10**9, 'duration_s': 60.0,
    }  # fmt: skip
    return VideoFacts(**{**base, **kw})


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


def test_the_source_films_chapters_are_not_copied_into_the_file_the_engine_reads() -> None:
    """ffmpeg's mp4 muxer turns the input's chapters into a text track as long as the film; GStreamer's qtdemux
    then drops the short video track as a "preview" and the engine refuses the copy ("no playable streams"). ffmpeg
    docs, ``-map_chapters``: a negative input index disables chapter copying."""
    args = argv(facts())
    assert args[args.index('-map_chapters') + 1] == '-1'


def _run_with(monkeypatch: pytest.MonkeyPatch, outcome: object) -> list[dict[str, Any]]:
    """Run the copy job with ``run_bound`` giving ``outcome`` (an exception is raised); the follow-up starts."""
    started: list[dict[str, Any]] = []

    async def run_bound(_ctx: object, **_kw: object) -> dict[str, Any]:
        if isinstance(outcome, BaseException):
            raise outcome
        return cast('dict[str, Any]', outcome)

    async def start(
        project: object, kind: str, key: str, *, params: dict[str, str], **kw: Any
    ) -> bool:
        started.append({'kind': kind, 'key': key, 'params': params, **kw})
        return True

    monkeypatch.setattr(analysis_copy.job_common, 'run_bound', run_bound)
    monkeypatch.setattr(analysis_copy, 'start_job_or_busy', start)
    return started


def _ctx() -> Any:
    return SimpleNamespace(
        params={'image_id': 'a0089191-8a29-caad-3338-d8dde51b2549'},
        project_id=uuid.UUID(int=1),
        job_id=uuid.UUID(int=2),
    )


@pytest.mark.asyncio
async def test_a_copy_that_cannot_be_made_hands_the_video_back_to_the_analysis_to_be_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The copy job does not write the refusal itself (it cannot know why the engine turned the original away,
    ``video_unreadable`` or ``video_codec``, and a refusal it wrote by guess named the wrong cause for a damaged
    file). The analysis starts again, asks the engine, finds the copy failed and refuses by the engine's code."""
    started = _run_with(monkeypatch, JobFailedError('unsupported_input', 'cannot convert'))
    with pytest.raises(JobFailedError):
        await analysis_copy.run(_ctx())
    (call,) = started
    assert call['kind'] == 'library_video_analyse'
    assert call['params'] == {
        'image_id': 'a0089191-8a29-caad-3338-d8dde51b2549',
        'priority': 'fresh',
        'analysis_copy': 'failed',
    }
    assert call['parent_job_id'] == uuid.UUID(int=2)


@pytest.mark.asyncio
async def test_a_copy_job_that_crashes_also_hands_the_video_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A handler error left the ledger row waiting for a copy that would never come (the wire id slip)."""
    started = _run_with(monkeypatch, ValueError('boom'))
    with pytest.raises(ValueError, match='boom'):
        await analysis_copy.run(_ctx())
    assert [c['params']['analysis_copy'] for c in started] == ['failed']


@pytest.mark.asyncio
async def test_a_copy_that_is_made_starts_the_analysis_with_no_failure_mark(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = _run_with(monkeypatch, {'bytes': 10, 'ready_s': 2.0})
    await analysis_copy.run(_ctx())
    assert 'analysis_copy' not in started[0]['params']


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('nvdec', 'codec', 'reason'),
    [(True, ('apch', 'apch'), 'codec_not_decodable'), (False, ('avc1', 'avc1.640028'), 'no_nvdec')],
)
async def test_the_result_records_the_software_decode_and_why(
    monkeypatch: pytest.MonkeyPatch, nvdec: bool, codec: tuple[str, str], reason: str
) -> None:
    async def proven(_ctx: object) -> bool:
        return nvdec

    async def write_mp4(*_a: object, **_kw: object) -> int:
        return 77

    monkeypatch.setattr(analysis_copy.transcode, 'nvdec_proven', proven)
    monkeypatch.setattr(analysis_copy.mp4_copy, 'write_mp4', write_mp4)
    playable = SimpleNamespace(facts=facts(codec=codec[0], codec_string=codec[1], bit_depth=8))
    folder = video_keys.playable_folder(7, uuid.UUID(int=1), 'analysis', 4)
    got = await analysis_copy._convert(
        fake_job_context(object()),
        cast('JobPlayable', playable),
        folder,
        cast('Store', object()),
        ffmpeg.run,
    )
    assert got == {
        'bytes': 77,
        'ready_s': 60.0,
        'encoder': 'hardware',
        'decoder': 'cpu',
        'encoder_fallback': None,
        'decoder_fallback': reason,
    }
