"""A saved copy of a video's trim or highlight (``services/library/video/clip_job.py``).

Pages read: ffmpeg "-ss position (input/output)" (before ``-i`` the input is seeked and, when transcoding, the
extra stretch up to the position is decoded and discarded, so the cut is frame-accurate), "-t" (on the output it
stops after the duration), the mov muxer's ``+faststart``; the encoders are the render's
(``gpu_media.render_args``). The jobs table read and the plan of its statement are the wave run.
"""

from __future__ import annotations

import hashlib
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pytest
from _video_fakes import IMAGE_ID, video_row

from src.core.exceptions import RequestRejectedError
from src.domain.job_failure import JobFailedError
from src.domain.video_codec import VideoFacts
from src.schemas.curation.library_video_analysis import VideoClipRequest
from src.services.library.video import clip_job, ffmpeg
from src.services.library.video.gpu_media import render_args
from tests._fake_args import fake_job_context


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from src.services.library.video.clip_job import ClipStore
    from src.services.library.video.gpu_media import Encoder

PROJECT = uuid.uuid4()
PROJECT_KEY = 7
SRC = Path('/data/source/a.mov')
DST = Path('/data/store/x/clip.mp4.part')


def facts(**overrides: Any) -> VideoFacts:
    values: dict[str, Any] = {
        'container': 'mov', 'codec': 'hvc1', 'codec_string': 'hvc1.1.6.L153.B0',
        'audio_codec': 'mp4a.40.2', 'bit_depth': 8, 'transfer': 'sdr', 'width': 3840,
        'height': 2160, 'rotation_deg': 0, 'frame_rate': 29.97, 'size_bytes': 10**9,
        'duration_s': 120.0,
    }  # fmt: skip
    values.update(overrides)
    return VideoFacts(**values)


def argv_of(f: VideoFacts, *, encoder: Encoder = 'hardware', nvdec: bool = True) -> list[str]:
    return clip_job.clip_argv(f, SRC, DST, 12.5, 20.0, encoder=encoder, nvdec=nvdec)


def value(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


# --- the argv ----------------------------------------------------------------------------------


def test_the_hardware_copy_seeks_the_input_and_cuts_a_length_after_it() -> None:
    argv = argv_of(facts())
    assert argv.index('-ss') < argv.index('-i') < argv.index('-t')
    assert value(argv, '-ss') == '12.500'
    assert value(argv, '-t') == '7.500'
    assert argv[argv.index('-protocol_whitelist') : argv.index('-i') + 2] == [
        '-protocol_whitelist', 'file', '-f', 'mov', '-i', str(SRC),
    ]  # fmt: skip


def test_the_hardware_copy_is_h264_from_nvenc_and_aac_with_the_index_first() -> None:
    argv = argv_of(facts())
    codec = argv[argv.index('-c:v') : argv.index('-c:v') + len(render_args('hardware'))]
    assert codec == render_args('hardware')
    assert value(argv, '-c:v') == 'h264_nvenc'
    assert value(argv, '-c:a') == 'aac'
    assert value(argv, '-movflags') == '+faststart'
    assert argv[-3:] == ['-f', 'mp4', str(DST)]
    assert '0:a:0?' in argv, 'a video with no sound still copies'


def test_the_hardware_copy_keeps_the_size_of_the_original() -> None:
    chain = value(argv_of(facts()), '-vf').split(',')
    assert 'scale_cuda=format=yuv420p' in chain
    assert not any('w=' in step for step in chain)


def test_the_hardware_copy_decodes_on_nvdec_only_what_it_can() -> None:
    assert '-hwaccel' in argv_of(facts())
    assert '-hwaccel' not in argv_of(facts(codec='apch', codec_string='apch'))
    assert '-hwaccel' not in argv_of(facts(), nvdec=False)


def test_the_fallback_copy_is_h264_from_libx264_on_the_cpu() -> None:
    argv = argv_of(facts(), encoder='cpu')
    assert value(argv, '-c:v') == 'libx264'
    assert argv[argv.index('-c:v') : argv.index('-c:v') + len(render_args('cpu'))] == render_args(
        'cpu'
    )
    assert '-hwaccel' in argv, (
        'the CPU encoder is still fed by NVDEC where the card takes the stream'
    )
    assert '-hwaccel_output_format' not in argv, 'a CPU filter chain gets its frames copied back'
    assert '-hwaccel' not in argv_of(facts(), encoder='cpu', nvdec=False)
    assert '-hwaccel' not in argv_of(facts(codec='apch', codec_string='apch'), encoder='cpu')
    assert value(argv, '-vf') == 'format=yuv420p'
    assert argv.index('-ss') < argv.index('-i') < argv.index('-t')
    assert value(argv, '-movflags') == '+faststart'


def test_an_hdr_source_is_tone_mapped_to_sdr_on_either_encoder() -> None:
    hlg = facts(bit_depth=10, transfer='hlg')
    assert 'tonemap_cuda' in value(argv_of(hlg), '-vf')
    cpu = value(argv_of(hlg, encoder='cpu'), '-vf')
    assert cpu.startswith('setparams=color_primaries=bt2020')
    assert 'tonemapx=format=yuv420p:p=bt709' in cpu


def test_a_quarter_turn_is_applied_on_the_card_and_by_autorotate_on_the_cpu() -> None:
    turned = facts(rotation_deg=90)
    assert 'transpose_cuda=dir=clock' in value(argv_of(turned), '-vf')
    cpu = argv_of(turned, encoder='cpu')
    assert 'transpose' not in value(cpu, '-vf')
    assert '-noautorotate' not in cpu


def test_a_file_the_scan_named_no_container_for_is_refused() -> None:
    with pytest.raises(ffmpeg.InputRefusedError):
        argv_of(facts(container=None))


def test_the_name_of_a_copy_says_its_source_and_its_span_in_milliseconds() -> None:
    key = clip_job.clip_key(PROJECT_KEY, IMAGE_ID, 'trim', 12.5, 20.0)
    assert key == (
        f'store/projects/{PROJECT_KEY}/derived/exports/video-clips/{IMAGE_ID.hex}/trim/12500-20000.mp4'
    )
    assert key.startswith(clip_job.clip_folder(PROJECT_KEY, IMAGE_ID, 'trim') + '/')


# --- the job -----------------------------------------------------------------------------------


class Ctx:
    def __init__(self, params: dict[str, Any]) -> None:
        self.job_id = uuid.uuid4()
        self.params = params

    def cancelled(self) -> bool:
        return False

    @asynccontextmanager
    async def session(self) -> AsyncIterator[object]:
        yield object()


class Store:
    """A store over a folder: the original is a file in it, the copies are written beside it."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def _path(self, key: str) -> Path:
        return self.root / key

    def reserve_path(self, key: str) -> Path:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def commit(self, part_key: str, final_key: str) -> None:
        self._path(part_key).rename(self._path(final_key))

    def exists(self, key: str) -> bool:
        return self._path(key).is_file()

    def list_prefix(self, prefix: str) -> list[str]:
        base = self._path(prefix)
        return [str(p.relative_to(self.root)) for p in sorted(base.rglob('*')) if p.is_file()]

    def delete_prefix(self, prefix: str) -> int:
        path = self._path(prefix)
        if path.is_file():
            path.unlink()
            return 1
        shutil.rmtree(path, ignore_errors=True)
        return 0

    def remote(self, _root: str) -> bool:
        return False


class World:
    def __init__(self, tmp_path: Path) -> None:
        self.store = Store(tmp_path)
        self.original = tmp_path / 'original.mov'
        self.original.write_bytes(b'the original bytes' * 100)
        self.video: dict[str, Any] | None = video_row(duration_s=120.0, path='source/a.mov')
        self.encoder = ('hardware', True)
        self.results: list[ffmpeg.RunResult] = []
        self.argvs: list[list[str]] = []

    def sha(self) -> str:
        return hashlib.sha256(self.original.read_bytes()).hexdigest()


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> World:
    w = World(tmp_path)

    async def video_by_image_id(*_a: Any) -> dict[str, Any] | None:
        return w.video

    async def encoder_for(_ctx: Any) -> tuple[str, bool]:
        return w.encoder

    @asynccontextmanager
    async def source_file(*_a: Any) -> AsyncIterator[Path]:
        yield w.original

    monkeypatch.setattr(clip_job.reads, 'video_by_image_id', video_by_image_id)
    monkeypatch.setattr(clip_job, '_encoder_for', encoder_for)
    monkeypatch.setattr(clip_job.job_common, 'source_file', source_file)
    return w


def _params(source: str = 'trim', start_s: float = 12.5, end_s: float = 20.0) -> dict[str, Any]:
    return {'image_id': IMAGE_ID.hex, 'source': source, 'start_s': start_s, 'end_s': end_s}


def _execute(w: World, params: dict[str, Any] | None = None) -> Any:
    def run_ffmpeg(argv: list[str], **_kw: Any) -> ffmpeg.RunResult:
        w.argvs.append(argv)
        result = w.results.pop(0) if w.results else ffmpeg.RunResult(0, '', False, False)
        if result.ok:
            Path(argv[-1]).write_bytes(b'mp4 bytes')
        return result

    return clip_job.execute(
        fake_job_context(Ctx(params or _params())),
        project=PROJECT,
        project_key=PROJECT_KEY,
        store=cast('ClipStore', w.store),
        run_ffmpeg=run_ffmpeg,
    )


@pytest.mark.asyncio
async def test_the_copy_is_cut_into_the_exports_kind_and_the_original_is_untouched(
    world: World,
) -> None:
    before = world.sha()
    done = await _execute(world)
    final = clip_job.clip_key(PROJECT_KEY, IMAGE_ID, 'trim', 12.5, 20.0)
    assert done == {
        'key': final,
        'duration_s': 7.5,
        'encoder': 'hardware',
        'decoder': 'hardware',
        'encoder_fallback': None,
        'decoder_fallback': None,
    }
    assert world.store.exists(final)
    assert not world.store.exists(final + '.part')
    assert 'exports' in final
    assert world.sha() == before
    assert value(world.argvs[0], '-c:v') == 'h264_nvenc'


@pytest.mark.asyncio
async def test_nvenc_that_cannot_open_a_session_is_tried_again_on_libx264(world: World) -> None:
    world.results = [ffmpeg.RunResult(1, 'OpenEncodeSessionEx failed: out of memory', False, False)]
    done = await _execute(world)
    assert done['encoder'] == 'cpu'
    assert done['encoder_fallback'] == 'nvenc_open_failed'
    assert [value(a, '-c:v') for a in world.argvs] == ['h264_nvenc', 'libx264']


@pytest.mark.asyncio
async def test_a_worker_that_proved_no_encoder_goes_straight_to_the_cpu(world: World) -> None:
    world.encoder = ('cpu', False)
    done = await _execute(world)
    assert done['encoder'] == 'cpu'
    assert done['encoder_fallback'] == 'no_nvenc'
    assert done['decoder'] == 'cpu'
    assert done['decoder_fallback'] == 'no_nvdec'
    assert [value(a, '-c:v') for a in world.argvs] == ['libx264']


@pytest.mark.asyncio
async def test_a_failure_that_is_not_the_encoders_is_not_tried_again_and_leaves_no_file(
    world: World,
) -> None:
    world.results = [ffmpeg.RunResult(1, 'Invalid data found when processing input', False, False)]
    before = world.sha()
    with pytest.raises(JobFailedError) as failed:
        await _execute(world)
    assert failed.value.code == 'unsupported_input'
    assert len(world.argvs) == 1
    assert world.store.list_prefix(clip_job.clip_folder(PROJECT_KEY, IMAGE_ID, 'trim')) == []
    assert world.sha() == before


@pytest.mark.asyncio
async def test_a_copy_that_already_exists_is_left_as_it_is(world: World) -> None:
    final = clip_job.clip_key(PROJECT_KEY, IMAGE_ID, 'trim', 12.5, 20.0)
    world.store.reserve_path(final).write_bytes(b'made before')
    done = await _execute(world)
    assert 'skipped' in done
    assert world.argvs == []


@pytest.mark.asyncio
async def test_a_new_copy_of_a_source_replaces_the_older_span_of_that_source_only(
    world: World,
) -> None:
    older = clip_job.clip_key(PROJECT_KEY, IMAGE_ID, 'trim', 1.0, 9.0)
    other = clip_job.clip_key(PROJECT_KEY, IMAGE_ID, 'highlight', 1.0, 9.0)
    world.store.reserve_path(older).write_bytes(b'old')
    world.store.reserve_path(other).write_bytes(b'the highlight')
    await _execute(world)
    assert not world.store.exists(older)
    assert world.store.exists(other)


@pytest.mark.asyncio
async def test_a_span_the_video_does_not_hold_is_a_failed_job(world: World) -> None:
    with pytest.raises(JobFailedError):
        await _execute(world, _params(end_s=500.0))
    assert world.argvs == []


@pytest.mark.asyncio
async def test_a_video_the_library_does_not_hold_is_skipped(world: World) -> None:
    world.video = None
    assert 'skipped' in await _execute(world)
    assert world.argvs == []


# --- the request and the state -----------------------------------------------------------------


class _Tx:
    async def __aenter__(self) -> object:
        return object()

    async def __aexit__(self, *_a: Any) -> None:
        return None


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch, world: World) -> dict[str, Any]:
    seen: dict[str, Any] = {'trim': None, 'highlight': None, 'job': None, 'started': []}

    async def span_for(_s: Any, _p: Any, _video: Any, source: str) -> Any:
        return seen[source]

    async def latest_job(*_a: Any) -> Any:
        return seen['job']

    async def start_job(_s: Any, kind: str, project: Any, **kwargs: Any) -> Any:
        seen['started'].append((kind, kwargs))
        return type('S', (), {'job': type('J', (), {'id': uuid.uuid4()})()})()

    monkeypatch.setattr(clip_job, 'async_session_factory', lambda: lambda: _Tx())
    monkeypatch.setattr(clip_job, 'project_tx', lambda _s, _p: _Tx())
    monkeypatch.setattr(clip_job, '_span_for', span_for)
    monkeypatch.setattr(clip_job.video_clip_reads, 'latest_job', latest_job)
    monkeypatch.setattr(clip_job, 'start_job', start_job)
    monkeypatch.setattr(clip_job, 'build_rooted_store', lambda _roots: world.store)
    monkeypatch.setattr(clip_job, 'storage_root_paths', dict)
    monkeypatch.setattr(clip_job, 'current_project_key', lambda: PROJECT_KEY)
    return seen


@pytest.mark.asyncio
async def test_a_copy_of_a_trim_the_video_does_not_have_is_refused_in_words(
    asked: dict[str, Any],
) -> None:
    with pytest.raises(RequestRejectedError) as refused:
        await clip_job.request_copy(PROJECT, IMAGE_ID, VideoClipRequest(source='trim'))
    assert refused.value.status_code == 409
    assert refused.value.detail['error'] == 'clip_no_trim'
    assert asked['started'] == []


@pytest.mark.asyncio
async def test_a_copy_of_a_highlight_the_video_does_not_have_is_refused(
    asked: dict[str, Any],
) -> None:
    with pytest.raises(RequestRejectedError) as refused:
        await clip_job.request_copy(PROJECT, IMAGE_ID, VideoClipRequest(source='highlight'))
    assert refused.value.detail['error'] == 'clip_no_highlight'


@pytest.mark.asyncio
async def test_a_copy_of_the_highlight_starts_the_job_with_the_span_the_person_saw(
    asked: dict[str, Any],
) -> None:
    asked['highlight'] = (71.0, 79.0)
    ref = await clip_job.request_copy(PROJECT, IMAGE_ID, VideoClipRequest(source='highlight'))
    assert ref is not None
    ((kind, kwargs),) = asked['started']
    assert kind == 'library_video_clip'
    assert kwargs['params'] == {
        'image_id': IMAGE_ID.hex, 'source': 'highlight', 'start_s': 71.0, 'end_s': 79.0,
    }  # fmt: skip


@pytest.mark.asyncio
async def test_a_trim_past_the_end_of_the_video_is_refused(asked: dict[str, Any]) -> None:
    asked['trim'] = (100.0, 130.0)
    with pytest.raises(RequestRejectedError) as refused:
        await clip_job.request_copy(PROJECT, IMAGE_ID, VideoClipRequest(source='trim'))
    assert refused.value.detail['error'] == 'video_trim_range'


@pytest.mark.asyncio
async def test_a_video_the_library_does_not_show_has_no_copy_to_ask_for(
    world: World, asked: dict[str, Any]
) -> None:
    world.video = None
    assert await clip_job.request_copy(PROJECT, IMAGE_ID, VideoClipRequest(source='trim')) is None
    assert await clip_job.copy_state(PROJECT, IMAGE_ID, 'url') is None


async def _state(world: World) -> Any:
    got = await clip_job.copy_state(PROJECT, IMAGE_ID, 'url')
    assert got is not None
    return got


@pytest.mark.asyncio
async def test_with_nothing_asked_for_there_is_no_copy(world: World, asked: dict[str, Any]) -> None:
    got = await _state(world)
    assert (got.state, got.source, got.file_url) == ('none', None, None)
    assert got.words == 'No copy saved.'


@pytest.mark.parametrize(
    ('status', 'state'),
    [
        ('queued', 'waiting'),
        ('paused', 'waiting'),
        ('running', 'running'),
        ('cancelling', 'running'),
    ],
)
@pytest.mark.asyncio
async def test_a_job_that_is_live_says_waiting_or_running(
    world: World, asked: dict[str, Any], status: str, state: str
) -> None:
    asked['job'] = clip_job.video_clip_reads.ClipJob(status, 'trim', 12.5, 20.0)
    got = await _state(world)
    assert (got.state, got.source, got.duration_s, got.file_url) == (state, 'trim', 7.5, None)


@pytest.mark.asyncio
async def test_a_finished_job_whose_file_is_there_is_a_done_copy_with_its_download(
    world: World, asked: dict[str, Any]
) -> None:
    asked['job'] = clip_job.video_clip_reads.ClipJob('completed', 'highlight', 71.0, 79.0)
    world.store.reserve_path(
        clip_job.clip_key(PROJECT_KEY, IMAGE_ID, 'highlight', 71.0, 79.0)
    ).write_bytes(b'x')
    got = await _state(world)
    assert (got.state, got.source, got.file_url, got.duration_s) == (
        'done',
        'highlight',
        'url',
        8.0,
    )


@pytest.mark.asyncio
async def test_a_copy_of_the_trim_as_it_was_is_not_the_copy_of_the_trim_as_it_is(
    world: World, asked: dict[str, Any]
) -> None:
    asked['trim'] = (30.0, 50.0)
    world.store.reserve_path(
        clip_job.clip_key(PROJECT_KEY, IMAGE_ID, 'trim', 12.5, 20.0)
    ).write_bytes(b'x')
    assert (await _state(world)).state == 'none'


@pytest.mark.asyncio
async def test_a_failed_job_with_no_file_says_failed(world: World, asked: dict[str, Any]) -> None:
    asked['job'] = clip_job.video_clip_reads.ClipJob('failed', 'trim', 12.5, 20.0)
    got = await _state(world)
    assert (got.state, got.words) == ('failed', 'The copy could not be saved.')


@pytest.mark.asyncio
async def test_the_download_is_the_done_copy_as_an_attachment_and_nothing_before(
    world: World, asked: dict[str, Any]
) -> None:
    assert await clip_job.copy_file(PROJECT, IMAGE_ID) is None
    asked['job'] = clip_job.video_clip_reads.ClipJob('completed', 'highlight', 71.0, 79.0)
    key = clip_job.clip_key(PROJECT_KEY, IMAGE_ID, 'highlight', 71.0, 79.0)
    world.store.reserve_path(key).write_bytes(b'x')
    stored = await clip_job.copy_file(PROJECT, IMAGE_ID)
    assert stored is not None
    assert (stored.key, stored.media_type) == (key, 'video/mp4')
    assert 'attachment' in stored.headers['content-disposition']
    assert 'highlight' in stored.headers['content-disposition']
