"""The highlight job (``services/library/video/highlights.py``): the loudness child's arguments, the frames the
scorer reads, and the job with its reads and its child faked.

Pages read: ffmpeg-filters "ebur128" (``metadata=1`` injects ``lavfi.r128.M`` into 100 ms frames) and "ametadata"
(``mode=print`` with a ``key`` writes the pairs that match to ``file``); ffmpeg "-ss" is not used here (the whole
sound is measured). The database half (the reads' plans) is the wave run (``tests/db/test_video_plans.py``).
"""

from __future__ import annotations

import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pytest
from _video_fakes import IMAGE_ID, video_row

from src.db.repos.video_object_reads import ObjectTrack
from src.db.repos.video_signal_reads import FaceStats, FrameRow
from src.domain.job_failure import JobFailedError
from src.services.library.video import ffmpeg, highlights
from tests._fake_args import fake_job_context


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from src.services.privacy.video_burn.job import Store

PROJECT = uuid.uuid4()
SRC = Path('/data/source/a.mov')


class Ctx:
    """The parts of a job context the highlight job uses."""

    def __init__(self) -> None:
        self.job_id = uuid.uuid4()
        self.params = {'image_id': IMAGE_ID.hex}

    def cancelled(self) -> bool:
        return False

    @asynccontextmanager
    async def session(self) -> AsyncIterator[object]:
        yield object()


# --- the child's arguments ---------------------------------------------------------------------


def test_the_loudness_is_measured_from_the_sound_alone_into_a_file() -> None:
    out = Path('/scratch/video-highlight/abc/loudness.txt')
    argv = highlights.loudness_argv('mov', SRC, out)
    graph = argv[argv.index('-af') + 1]
    assert graph == f'ebur128=metadata=1,ametadata=mode=print:key=lavfi.r128.M:file={out}'
    assert argv[argv.index('-protocol_whitelist') : argv.index('-i') + 2] == [
        '-protocol_whitelist', 'file', '-f', 'mov', '-i', str(SRC),
    ]  # fmt: skip
    assert '-vn' in argv
    assert argv[-3:] == ['-f', 'null', '-']


def test_a_scratch_path_a_filtergraph_would_need_escaped_is_refused() -> None:
    with pytest.raises(ValueError, match='plain path'):
        highlights.loudness_argv('mov', SRC, Path("/scratch/it's:here/loudness.txt"))


def test_a_file_the_scan_named_no_container_for_is_refused() -> None:
    with pytest.raises(ffmpeg.InputRefusedError):
        highlights.loudness_argv(None, SRC, Path('/scratch/x/loudness.txt'))


# --- the frames --------------------------------------------------------------------------------


def test_the_stored_signals_become_the_frames_the_scorer_reads() -> None:
    rows = [
        FrameRow(10, 1.0, 0, 5.0, 0.1),
        FrameRow(11, 2.0, 0, 6.0, 0.0),
        FrameRow(12, 9.0, 1, 7.0, None),
    ]
    faces = {11: FaceStats(0.04, 0.5)}
    tracks = [ObjectTrack(1, 1, 'dog', 1.5, 3.0, 2.0, 0.9, 2.0)]
    frames = highlights.build_frames(rows, faces, tracks)
    assert [(f.t_s, f.segment_no, f.face_area, f.open_share, f.object_seen) for f in frames] == [
        (1.0, 0, None, None, False),
        (2.0, 0, 0.04, 0.5, True),
        (9.0, 1, None, None, False),
    ]


# --- the job -----------------------------------------------------------------------------------


class Wired:
    """What the faked reads answer and what the job wrote."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.video: dict[str, Any] | None = video_row(duration_s=60.0, audio_codec='mp4a.40.2')
        self.rows = [
            FrameRow(i, float(i), 0, 10.0 if 20 <= i <= 30 else 1.0, 0.0) for i in range(60)
        ]
        self.faces = {i: FaceStats(0.2, 1.0) for i in range(20, 31)}
        self.cues: list[tuple[float, float]] = []
        self.blur_limit: float | None = None
        self.eligible = True
        self.saved: list[dict[str, Any]] = []
        self.dropped = 0
        self.ledger: list[tuple[str, str | None]] = []
        self.argvs: list[list[str]] = []
        self.result = ffmpeg.RunResult(0, '', False, False)
        self.loudness = ''.join(
            f'frame:{i} pts:{i} pts_time:{i / 10}\nlavfi.r128.M=-25.000\n' for i in range(600)
        )


@pytest.fixture
def wired(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Wired:
    w = Wired(tmp_path)

    async def video_by_image_id(*_a: Any) -> dict[str, Any] | None:
        return w.video

    async def frames_of(*_a: Any) -> list[FrameRow]:
        return w.rows

    async def faces_by_frame(*_a: Any) -> dict[int, FaceStats]:
        return w.faces

    async def tracks_of_video(*_a: Any) -> list[ObjectTrack]:
        return []

    async def cues_of(*_a: Any) -> list[tuple[float, float]]:
        return w.cues

    async def blur_limit(*_a: Any) -> float | None:
        return w.blur_limit

    async def save(_s: Any, _p: Any, photo_key: int, **kwargs: Any) -> None:
        w.saved.append({'photo_key': photo_key, **kwargs})

    async def drop(*_a: Any) -> None:
        w.dropped += 1

    async def eligible(*_a: Any) -> bool:
        return w.eligible

    async def ledger(_ctx: Any, _p: Any, _k: int, state: str, reason: str | None = None) -> None:
        w.ledger.append((state, reason))

    @asynccontextmanager
    async def source_file(*_a: Any) -> AsyncIterator[Path]:
        yield SRC

    @asynccontextmanager
    async def scratch(_kind: str) -> AsyncIterator[Path]:
        yield w.tmp_path

    monkeypatch.setattr(highlights.library_video_reads, 'video_by_image_id', video_by_image_id)
    monkeypatch.setattr(highlights.video_signal_reads, 'frames_of', frames_of)
    monkeypatch.setattr(highlights.video_signal_reads, 'faces_by_frame', faces_by_frame)
    monkeypatch.setattr(highlights.video_object_reads, 'tracks_of_video', tracks_of_video)
    monkeypatch.setattr(highlights.video_signal_reads, 'cues_of', cues_of)
    monkeypatch.setattr(highlights.culling_profile, 'blur_limit', blur_limit)
    monkeypatch.setattr(highlights.writer, 'save', save)
    monkeypatch.setattr(highlights.writer, 'drop', drop)
    monkeypatch.setattr(highlights, '_eligible', eligible)
    monkeypatch.setattr(highlights, '_ledger', ledger)
    monkeypatch.setattr(highlights.job_common, 'source_file', source_file)
    monkeypatch.setattr(highlights, 'scratch_folder', scratch)
    return w


def _run(w: Wired) -> Any:
    def run_ffmpeg(argv: list[str], **_kw: Any) -> ffmpeg.RunResult:
        w.argvs.append(argv)
        written = re.search(r'file=(\S+)', argv[argv.index('-af') + 1])
        assert written is not None
        if w.result.ok:
            Path(written.group(1)).write_text(w.loudness)
        return w.result

    return highlights.execute(
        fake_job_context(Ctx()),
        project=PROJECT,
        store=cast('Store', object()),
        run_ffmpeg=run_ffmpeg,
    )


@pytest.mark.asyncio
async def test_the_highlight_is_the_planted_stretch_and_the_sound_was_measured(
    wired: Wired,
) -> None:
    done = await _run(wired)
    (saved,) = wired.saved
    assert saved['photo_key'] == 501
    assert (saved['start_s'], saved['end_s']) == (20.0, 30.0)
    assert saved['method'] == 'rubric_v2'
    assert 'faces' in saved['reasons']
    assert done['sound'] is True
    assert len(wired.argvs) == 1
    assert wired.ledger == [('done', None)]


@pytest.mark.asyncio
async def test_the_highlight_is_not_cut_inside_a_caption_cue(wired: Wired) -> None:
    wired.cues = [(15.0, 20.5), (21.5, 30.5), (31.5, 40.0)]
    await _run(wired)
    (saved,) = wired.saved
    for edge in (saved['start_s'], saved['end_s']):
        assert not any(start < edge < end for start, end in wired.cues)


@pytest.mark.asyncio
async def test_the_blur_limit_of_the_library_rejects_a_softer_window(wired: Wired) -> None:
    wired.rows = [
        FrameRow(i, float(i), 0, 8.0 if 20 <= i <= 30 else 30.0 if 40 <= i <= 50 else 1.0, 0.0)
        for i in range(60)
    ]
    wired.faces = {i: FaceStats(0.2, 1.0) for i in range(20, 31)} | {
        i: FaceStats(0.2, 1.0) for i in range(40, 51)
    }
    wired.blur_limit = 20.0
    await _run(wired)
    assert wired.saved[0]['start_s'] >= 38.0


@pytest.mark.asyncio
async def test_a_video_with_no_sound_runs_no_child(wired: Wired) -> None:
    assert wired.video is not None
    wired.video['audio_codec'] = None
    done = await _run(wired)
    assert wired.argvs == []
    assert done['sound'] is False
    assert (wired.saved[0]['start_s'], wired.saved[0]['end_s']) == (20.0, 30.0)


@pytest.mark.asyncio
async def test_a_video_an_excluded_person_is_in_gets_no_highlight_and_loses_the_one_it_had(
    wired: Wired,
) -> None:
    wired.eligible = False
    done = await _run(wired)
    assert wired.saved == []
    assert wired.dropped == 1
    assert wired.argvs == []
    assert wired.ledger == [('skipped', 'excluded')]
    assert 'skipped' in done


@pytest.mark.asyncio
async def test_a_video_the_library_does_not_hold_is_skipped(wired: Wired) -> None:
    wired.video = None
    assert 'skipped' in await _run(wired)
    assert wired.saved == []
    assert wired.ledger == []


@pytest.mark.asyncio
async def test_a_video_with_no_analysed_frame_is_not_chosen_for(wired: Wired) -> None:
    wired.rows = []
    assert 'skipped' in await _run(wired)
    assert wired.saved == []
    assert wired.ledger == [('failed', 'no_frames')]


@pytest.mark.asyncio
async def test_a_sound_ffmpeg_cannot_decode_leaves_the_highlight_to_the_pictures(
    wired: Wired,
) -> None:
    wired.result = ffmpeg.RunResult(1, 'Invalid data found when processing input', False, False)
    done = await _run(wired)
    assert done['sound'] is False
    assert (wired.saved[0]['start_s'], wired.saved[0]['end_s']) == (20.0, 30.0)


@pytest.mark.asyncio
async def test_a_run_that_timed_out_fails_the_job_and_writes_no_highlight(wired: Wired) -> None:
    wired.result = ffmpeg.RunResult(-9, '', True, False)
    with pytest.raises(JobFailedError) as failed:
        await _run(wired)
    assert failed.value.code == 'timeout'
    assert wired.saved == []
    assert wired.ledger == [('failed', 'timeout')]
