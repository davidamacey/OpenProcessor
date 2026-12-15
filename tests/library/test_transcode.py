"""The HLS transcode: its argv, its playlists and its job body (against a database).

Sources: ffmpeg-formats "hls" (<https://ffmpeg.org/ffmpeg-formats.html#hls-2>), RFC 8216
(<https://www.rfc-editor.org/rfc/rfc8216>), Jellyfin's ``EncodingHelper.cs`` NVIDIA chain.
"""

from __future__ import annotations

import asyncio
import threading
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from _playables import FakeJobContext, playable_row, seed_playable, seed_video
from fakes import fake_ffmpeg
from fixtures.job_rows import make_project, sql

from src.clients.storage.roots import RootedStore
from src.config.job_kinds import KINDS
from src.config.queue import TaskQueues
from src.domain import video_keys
from src.domain.job_failure import JobFailedError
from src.domain.video_codec import VideoFacts, probe_specs
from src.services.library.video import ffmpeg, gpu_media, job_common, transcode
from tests._fake_args import fake_job_context


if TYPE_CHECKING:
    from collections.abc import Callable


def facts(**overrides: Any) -> VideoFacts:
    values: dict[str, Any] = {
        'container': 'mov',
        'codec': 'avc1',
        'codec_string': 'avc1.640028',
        'audio_codec': 'mp4a.40.2',
        'bit_depth': 8,
        'transfer': 'sdr',
        'width': 1920,
        'height': 1080,
        'rotation_deg': 0,
        'frame_rate': 30.0,
        'size_bytes': 50_000_000,
        'duration_s': 60.0,
    }
    values.update(overrides)
    return VideoFacts(**values)


HLG = {
    'codec': 'hvc1',
    'codec_string': 'hvc1.2.4.L153.B0',
    'bit_depth': 10,
    'transfer': 'hlg',
}
SRC = Path('/data/source/a.mov')
OUT = Path('/data/store/x/transcode-1')


def argv_of(f: VideoFacts, nvdec: bool = True) -> list[str]:
    return transcode.hls_argv(f, SRC, OUT, nvdec)


def value(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


def vf(argv: list[str]) -> list[str]:
    return value(argv, '-vf').split(',')


def scale_of(argv: list[str]) -> str:
    return next(f for f in vf(argv) if f.startswith('scale_cuda'))


# --- the argv -----------------------------------------------------------------------------------


def test_an_sdr_h264_clip_is_scaled_and_encoded_without_a_tone_map() -> None:
    argv = argv_of(facts())
    assert argv[argv.index('-hwaccel') : argv.index('-hwaccel') + 4] == [
        '-hwaccel', 'cuda', '-hwaccel_output_format', 'cuda',
    ]  # fmt: skip
    assert scale_of(argv) == 'scale_cuda=w=1920:h=1080:format=yuv420p'
    assert not any(f.startswith(('tonemap_cuda', 'transpose_cuda')) for f in vf(argv))
    assert value(argv, '-c:v') == 'h264_nvenc'
    assert value(argv, '-c:a') == 'aac'
    assert argv[argv.index('-b:a') : argv.index('-b:a') + 4] == ['-b:a', '160k', '-ac', '2']


def test_an_hlg_clip_is_tone_mapped_to_sdr_before_the_scale() -> None:
    chain = vf(argv_of(facts(**HLG, width=3840, height=2160)))
    names = [f.split('=')[0] for f in chain]
    assert names.index('tonemap_cuda') < names.index('scale_cuda')
    assert chain[0] == (
        'setparams=color_primaries=bt2020:color_trc=arib-std-b67:colorspace=bt2020nc'
    )
    assert chain[names.index('tonemap_cuda')] == (
        'tonemap_cuda=format=yuv420p:p=bt709:t=bt709:m=bt709:tonemap=bt2390:peak=100:desat=0'
    )


def test_a_pq_clip_is_tagged_as_pq_before_the_tone_map() -> None:
    chain = vf(argv_of(facts(**{**HLG, 'transfer': 'pq'})))
    assert chain[0].endswith('color_trc=smpte2084:colorspace=bt2020nc')


@pytest.mark.parametrize(
    ('changes', 'expected'),
    [
        ({'width': 3840, 'height': 2160}, (1920, 1080)),
        ({'width': 3840, 'height': 2160, 'rotation_deg': 90}, (1080, 1920)),
        ({'width': 1921, 'height': 1081}, None),
        ({'width': 1280, 'height': 720}, (1280, 720)),
    ],
)
def test_the_output_size_equals_the_size_the_players_probe_asked_about(
    changes: dict[str, Any], expected: tuple[int, int] | None
) -> None:
    f = facts(**changes)
    spec = probe_specs(f, True)[-1].video
    assert spec is not None
    assert scale_of(argv_of(f)) == f'scale_cuda=w={spec.width}:h={spec.height}:format=yuv420p'
    if expected is not None:
        assert (spec.width, spec.height) == expected
    assert min(spec.width, spec.height) <= 1080


def test_a_ninety_degree_clip_is_rotated_on_the_card_and_its_matrix_is_neutralised() -> None:
    argv = argv_of(facts(width=1920, height=1080, rotation_deg=90))
    chain = vf(argv)
    names = [f.split('=')[0] for f in chain]
    assert chain[names.index('transpose_cuda')] == 'transpose_cuda=dir=clock'
    assert names.index('transpose_cuda') < names.index('scale_cuda')
    assert scale_of(argv) == 'scale_cuda=w=1080:h=1920:format=yuv420p'
    assert '-noautorotate' in argv
    assert argv[argv.index('-display_rotation') : argv.index('-display_rotation') + 2] == [
        '-display_rotation', '0',
    ]  # fmt: skip
    assert argv.index('-display_rotation') < argv.index('-i')


def test_a_270_clip_turns_the_other_way_and_an_upright_clip_keeps_its_matrix_alone() -> None:
    assert 'transpose_cuda=dir=cclock' in vf(argv_of(facts(rotation_deg=270)))
    assert 'transpose_cuda=dir=reversal' in vf(argv_of(facts(rotation_deg=180)))
    assert '-display_rotation' not in argv_of(facts())


@pytest.mark.parametrize(
    'source',
    [
        {'codec': 'apch', 'codec_string': 'apch', 'bit_depth': 10},
        {'codec': 'hvc1', 'codec_string': 'hvc1.4.10.L153.B0', 'bit_depth': 10},
    ],
)
def test_prores_and_a_422_source_use_software_decode_then_upload_to_the_card(
    source: dict[str, Any],
) -> None:
    argv = argv_of(facts(**source))
    assert '-hwaccel' not in argv
    assert '-noautoscale' not in argv
    assert vf(argv)[1:3] == ['format=p010le', 'hwupload_cuda']


def test_software_decode_of_an_8_bit_clip_uploads_nv12() -> None:
    chain = vf(argv_of(facts(), nvdec=False))
    assert '-hwaccel' not in argv_of(facts(), nvdec=False)
    assert chain[1:3] == ['format=nv12', 'hwupload_cuda']


def test_a_stream_nvdec_cannot_decode_is_never_given_hardware_decode() -> None:
    assert gpu_media.hardware_decodable(facts())
    assert not gpu_media.hardware_decodable(facts(codec_string=None))
    assert not gpu_media.hardware_decodable(facts(bit_depth=10, codec_string='avc1.6E001F'))
    assert gpu_media.hardware_decodable(facts(**HLG))
    assert not gpu_media.hardware_decodable(facts(codec='hvc1', codec_string='hvc1.4.10.L93'))
    assert not gpu_media.hardware_decodable(facts(codec='vp09', codec_string='vp09.01.10.08'))
    assert gpu_media.hardware_decodable(facts(codec='av01', codec_string='av01.0.08M.10'))


def test_keyframes_are_forced_idr_on_a_constant_rate_and_there_is_no_gop_size() -> None:
    argv = argv_of(facts(frame_rate=29.97002997))
    assert value(argv, '-force_key_frames') == 'expr:gte(t,n_forced*6)'
    assert value(argv, '-forced-idr') == '1'
    assert value(argv, '-fps_mode') == 'cfr'
    assert value(argv, '-r') == '29.97'
    assert '-g' not in argv
    assert value(argv, '-r') == '29.97'
    assert value(argv_of(facts(frame_rate=None)), '-r') == '30'


def test_the_encoder_and_the_hls_muxer_options() -> None:
    argv = argv_of(facts())
    assert argv[argv.index('-preset') : argv.index('-preset') + 2] == ['-preset', 'p5']
    assert value(argv, '-maxrate') == '12000000'
    assert value(argv, '-bufsize') == '24000000'
    assert value(argv, '-hls_playlist_type') == 'event'
    assert value(argv, '-hls_segment_type') == 'fmp4'
    assert value(argv, '-hls_time') == '6'
    assert value(argv, '-hls_flags') == 'independent_segments+temp_file'
    assert value(argv, '-hls_segment_filename') == '/data/store/x/transcode-1/seg_%05d.m4s'
    assert argv[-1] == '/data/store/x/transcode-1/ffmpeg.m3u8'
    assert '-ss' not in argv  # the output starts at the original's time 0


def test_every_argv_forces_the_demuxer_and_the_file_protocol_before_the_input() -> None:
    for nvdec in (True, False):
        argv = argv_of(facts(), nvdec)
        assert argv.index('-protocol_whitelist') < argv.index('-f') < argv.index('-i')
        assert value(argv, '-protocol_whitelist') == 'file'
        assert argv[argv.index('-f') + 1] == 'mov'


def test_a_null_container_is_refused_before_an_argv_exists() -> None:
    with pytest.raises(ffmpeg.InputRefusedError):
        argv_of(facts(container=None))


# --- the playlists ------------------------------------------------------------------------------


def test_the_vod_playlist_lists_every_segment_up_front_and_ends() -> None:
    lines = transcode.vod_playlist(61.0).splitlines()
    assert lines[:6] == [
        '#EXTM3U',
        '#EXT-X-VERSION:7',
        '#EXT-X-TARGETDURATION:6',
        '#EXT-X-PLAYLIST-TYPE:VOD',
        '#EXT-X-INDEPENDENT-SEGMENTS',
        '#EXT-X-MAP:URI="init.mp4"',
    ]
    assert sum(line.startswith('seg_') for line in lines) == 11
    assert lines[-3:] == ['#EXTINF:1.000,', 'seg_00010.m4s', '#EXT-X-ENDLIST']
    assert lines[6:8] == ['#EXTINF:6.000,', 'seg_00000.m4s']


def test_a_video_that_is_an_exact_multiple_has_no_short_last_segment() -> None:
    assert transcode.vod_playlist(12.0).count('#EXTINF:6.000,') == 2


def test_a_video_with_no_duration_has_no_playlist() -> None:
    with pytest.raises(ValueError, match='no duration'):
        transcode.vod_playlist(0.0)


EVENT = """#EXTM3U
#EXT-X-VERSION:7
#EXT-X-TARGETDURATION:6
#EXT-X-MEDIA-SEQUENCE:0
#EXT-X-PLAYLIST-TYPE:EVENT
#EXT-X-MAP:URI="init.mp4"
#EXTINF:6.006000,
seg_00000.m4s
#EXTINF:6.006000,
seg_00001.m4s
#EXTINF:2.000000,
"""


def test_ready_seconds_sums_only_the_segments_that_are_listed() -> None:
    assert transcode.ready_seconds(EVENT) == pytest.approx(12.012)
    assert transcode.ready_seconds('') == 0.0
    assert transcode.ready_seconds('#EXTM3U\n#EXT-X-VERSION:7\n') == 0.0


def test_the_final_playlist_has_the_header_true_durations_and_the_end_tag() -> None:
    text = transcode.final_playlist(EVENT + 'seg_00002.m4s\n#EXT-X-ENDLIST\n')
    lines = text.splitlines()
    assert lines[2] == '#EXT-X-TARGETDURATION:6'
    assert lines[3] == '#EXT-X-PLAYLIST-TYPE:VOD'
    assert [line for line in lines if line.startswith('#EXTINF')] == [
        '#EXTINF:6.006,',
        '#EXTINF:6.006,',
        '#EXTINF:2.000,',
    ]
    assert lines[-1] == '#EXT-X-ENDLIST'
    assert 'EVENT' not in text


def test_a_longer_segment_raises_the_target_duration_as_rfc_8216_requires() -> None:
    text = transcode.final_playlist('#EXTINF:8.200000,\nseg_00000.m4s\n')
    assert '#EXT-X-TARGETDURATION:8' in text


def test_a_final_playlist_without_a_segment_is_an_error() -> None:
    with pytest.raises(ValueError, match='no segment'):
        transcode.final_playlist('#EXTM3U\n')


# --- progress -----------------------------------------------------------------------------------


def test_path_bytes_counts_a_file_a_folder_and_a_missing_path(tmp_path: Path) -> None:
    (tmp_path / 'a').write_bytes(b'12345')
    (tmp_path / 'b').write_bytes(b'123')
    assert job_common.path_bytes(tmp_path) == 8
    assert job_common.path_bytes(tmp_path / 'a') == 5
    assert job_common.path_bytes(tmp_path / 'nothing') == 0


def test_progress_writes_are_throttled_to_one_per_five_seconds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [1000.0]
    monkeypatch.setattr(job_common.time, 'monotonic', lambda: clock[0])
    written: list[tuple[float, int]] = []

    class Ctx:
        def cancelled(self) -> bool:
            return False

    async def go() -> None:
        progress = job_common.Progress(fake_job_context(Ctx()), 1, lambda seconds: (seconds, 7))

        async def fake(ready_s: float, size_bytes: int) -> bool:
            written.append((ready_s, size_bytes))
            return True

        monkeypatch.setattr(progress, 'write', fake)

        def calls() -> None:
            for second in range(1, 13):
                clock[0] = 1000.0 + second
                progress(float(second))

        worker = threading.Thread(target=calls)
        worker.start()
        while worker.is_alive():
            await asyncio.sleep(0.01)
        worker.join(timeout=5)

    asyncio.run(go())
    assert written == [(5.0, 7), (10.0, 7)]


# --- the kind ----------------------------------------------------------------------------------


def test_the_transcode_kind_runs_on_the_gpu_queue_one_at_a_time_per_video() -> None:
    kind = KINDS['library_video_transcode']
    assert kind.queue == TaskQueues.MEDIA_TRANSCODE
    assert kind.gpu_affinity == 'none'
    assert (kind.exclusive_group, kind.exclusive_scope) == ('library_video_transcode', 'image_id')
    assert kind.project_scope == 'project'
    assert (kind.soft_limit_s, kind.hard_limit_s, kind.max_queue_wait_s) == (7200, 7500, 7800)
    assert kind.soft_limit_s == transcode.SOFT_LIMIT_S


# --- the job body, against a database ------------------------------------------------------------

PROJECT_KEY = 7
FIRST_PLAYLIST = """#EXTM3U
#EXT-X-VERSION:7
#EXT-X-TARGETDURATION:6
#EXT-X-MEDIA-SEQUENCE:0
#EXT-X-PLAYLIST-TYPE:EVENT
#EXT-X-MAP:URI="init.mp4"
"""


class Runner:
    """Stands in for ``ffmpeg.run``: writes the output folder of its argv segment by segment.

    ``plan`` is one entry per call: ``'ok'`` writes ``segments`` segments and a finished playlist,
    ``('fail', stderr, segments)`` writes ``segments`` segments and fails with ``stderr``.
    """

    def __init__(self, *plan: Any, segments: int = 3) -> None:
        self.plan = list(plan) or ['ok']
        self.segments = segments
        self.calls: list[dict[str, Any]] = []
        self.index_at_start: list[str] = []
        self.on_start: Any = None

    def __call__(self, argv: list[str], **kwargs: Any) -> ffmpeg.RunResult:
        self.calls.append({'argv': argv, **kwargs})
        step = self.plan[min(len(self.calls), len(self.plan)) - 1]
        out_dir = Path(argv[-1]).parent
        index = out_dir / 'index.m3u8'
        self.index_at_start.append(index.read_text() if index.exists() else '')
        if self.on_start is not None:
            self.on_start()
        if step == 'ok':
            count, result = self.segments, ffmpeg.RunResult(0, '', False, False)
        else:
            _, stderr, count = step
            result = ffmpeg.RunResult(1, stderr, False, False)
        text = FIRST_PLAYLIST
        (out_dir / 'init.mp4').write_bytes(b'init')
        for number in range(count):
            (out_dir / f'seg_{number:05d}.m4s').write_bytes(b'0123456789')
            text += f'#EXTINF:6.000000,\nseg_{number:05d}.m4s\n'
            (Path(argv[-1])).write_text(text)
            kwargs['on_progress'](float(number * 6))
        if step == 'ok':
            Path(argv[-1]).write_text(text + '#EXT-X-ENDLIST\n')
        return result


@pytest.fixture
def store(tmp_path: Path) -> RootedStore:
    (tmp_path / 'source').mkdir()
    (tmp_path / 'source' / 'clip.mov').write_bytes(b'original')
    return RootedStore({'store': tmp_path / 'store'}, {'photos': tmp_path / 'source'})


def make_world(pg_env: Any, **columns: Any) -> tuple[Any, ...]:
    project = make_project(pg_env)
    job_id = uuid.uuid4()
    columns = {
        'container': 'mov',
        'codec': 'avc1',
        'codec_string': 'avc1.640028',
        'audio_codec': 'mp4a.40.2',
        'duration_s': 18.0,
        **columns,
    }
    photo_key, image_id = seed_video(pg_env, project, **columns)
    playable = seed_playable(pg_env, project, photo_key, mode='transcode', job_id=job_id)
    ctx = FakeJobContext(project, job_id, {'image_id': str(image_id), 'mode': 'transcode'})
    return pg_env, project, photo_key, image_id, playable, ctx


@pytest.fixture
def world(pg_env, bound_async_engine):
    return make_world(pg_env)


def folder_path(store: RootedStore, image_id: uuid.UUID, playable: int) -> Path:
    key = video_keys.playable_folder(PROJECT_KEY, image_id, 'transcode', playable)
    return store.local_path_for(key)


def execute(
    world: Any, store: RootedStore, runner: Callable[..., ffmpeg.RunResult], *, nvdec: bool = False
) -> Any:
    return asyncio.run(
        transcode.execute(
            world[5], project_key=PROJECT_KEY, store=store, run_ffmpeg=runner, nvdec=nvdec
        )
    )


@pytest.mark.db
def test_a_transcode_writes_the_vod_playlist_first_then_replaces_it_and_the_row_is_ready(
    world, store
) -> None:
    pg, _project, _vk, image_id, playable, _ctx = world
    runner = Runner()
    outcome = execute(world, store, runner)
    folder = folder_path(store, image_id, playable)
    assert sorted(p.name for p in folder.iterdir()) == [
        'ffmpeg.m3u8',
        'index.m3u8',
        'init.mp4',
        'seg_00000.m4s',
        'seg_00001.m4s',
        'seg_00002.m4s',
    ]
    assert runner.index_at_start[0] == transcode.vod_playlist(18.0)
    assert (folder / 'index.m3u8').read_text() == transcode.final_playlist(
        (folder / 'ffmpeg.m3u8').read_text()
    )
    assert outcome['ready_s'] == pytest.approx(18.0)
    assert outcome['bytes'] == sum(p.stat().st_size for p in folder.iterdir())
    # the fixture's worker proved no NVDEC: a recorded software decode, with NVENC encoding
    assert (outcome['encoder'], outcome['decoder'], outcome['decoder_fallback']) == (
        'hardware',
        'cpu',
        'no_nvdec',
    )
    row = playable_row(pg, playable)
    assert (row['state'], row['failure'], row['ready_s']) == ('ready', None, pytest.approx(18.0))
    assert row['bytes'] == outcome['bytes']
    assert runner.calls[0]['timeout_s'] <= 7200 - 120


@pytest.mark.db
def test_the_row_stops_waiting_when_the_job_starts_and_the_run_gets_the_cancel_flag(
    world, store
) -> None:
    pg, _project, _vk, _video_id, playable, _ctx = world
    seen: list[Any] = []
    runner = Runner()
    runner.on_start = lambda: seen.append(playable_row(pg, playable))
    execute(world, store, runner)
    assert seen[0]['ready_s'] == 0.0
    assert seen[0]['state'] == 'preparing'
    assert runner.calls[0]['cancelled']() is False


@pytest.mark.db
def test_a_failed_run_removes_the_folder_stores_a_closed_reason_and_fails_the_job(
    world, store
) -> None:
    pg, _project, _vk, image_id, playable, _ctx = world
    runner = Runner(('fail', 'x.mov: Invalid data found /data/store/projects/7/secret', 2))
    with pytest.raises(JobFailedError) as failed:
        execute(world, store, runner)  # no hardware decode: no retry
    assert failed.value.code == 'unsupported_input'
    assert '/' not in str(failed.value)
    assert len(runner.calls) == 1
    assert not folder_path(store, image_id, playable).exists()
    row = playable_row(pg, playable)
    assert (row['state'], row['failure'], row['bytes']) == ('failed', 'unsupported_input', 0)


@pytest.mark.db
def test_a_decode_failure_before_the_first_segment_is_retried_once_in_software(
    world, store
) -> None:
    pg, _project, _vk, _video_id, playable, _ctx = world
    runner = Runner(('fail', 'Error while decoding stream #0:0', 0), 'ok')
    outcome = execute(world, store, runner, nvdec=True)
    assert len(runner.calls) == 2
    assert '-hwaccel' in runner.calls[0]['argv']
    assert '-hwaccel' not in runner.calls[1]['argv']
    assert (outcome['decoder'], outcome['decoder_fallback']) == ('cpu', 'nvdec_failed')
    assert 'hwupload_cuda' in value(runner.calls[1]['argv'], '-vf')
    assert outcome['ready_s'] == pytest.approx(18.0)
    assert playable_row(pg, playable)['state'] == 'ready'
    assert runner.index_at_start[1] == transcode.vod_playlist(18.0)


@pytest.mark.db
def test_a_second_failure_is_not_retried_again(world, store) -> None:
    runner = Runner(('fail', 'Error while decoding', 0), ('fail', 'Error while decoding', 0))
    with pytest.raises(JobFailedError):
        execute(world, store, runner, nvdec=True)
    assert len(runner.calls) == 2


@pytest.mark.db
def test_a_missing_encoder_is_not_retried(world, store) -> None:
    pg, _project, _vk, _video_id, playable, _ctx = world
    runner = Runner(('fail', 'No NVENC capable devices found', 0))
    with pytest.raises(JobFailedError) as failed:
        execute(world, store, runner, nvdec=True)
    assert failed.value.code == 'encoder_unavailable'
    assert len(runner.calls) == 1
    assert playable_row(pg, playable)['failure'] == 'encoder_unavailable'


@pytest.mark.db
def test_a_failure_after_the_first_segment_is_not_retried(world, store) -> None:
    runner = Runner(('fail', 'Error while decoding', 1))
    with pytest.raises(JobFailedError):
        execute(world, store, runner, nvdec=True)
    assert len(runner.calls) == 1


@pytest.mark.db
def test_a_timeout_is_stored_as_timeout_and_a_cancel_ends_the_job_quietly(world, store) -> None:
    def timed_out(argv: list[str], **kwargs: Any) -> ffmpeg.RunResult:
        return ffmpeg.RunResult(-15, '', True, False)

    with pytest.raises(JobFailedError) as failed:
        execute(world, store, timed_out)
    assert failed.value.code == 'timeout'


@pytest.mark.db
def test_a_cancelled_run_removes_the_folder(world, store) -> None:
    pg, _project, _vk, image_id, playable, _ctx = world

    def cancelled(argv: list[str], **kwargs: Any) -> ffmpeg.RunResult:
        (Path(argv[-1]).parent / 'seg_00000.m4s').write_bytes(b'x')
        return ffmpeg.RunResult(-15, '', False, True)

    assert execute(world, store, cancelled) == {'cancelled': True}
    assert not folder_path(store, image_id, playable).exists()
    assert playable_row(pg, playable)['failure'] == 'cancelled'


@pytest.mark.db
def test_a_video_without_a_duration_fails_before_ffmpeg_starts(pg_env, bound_async_engine, store):
    world = make_world(pg_env, duration_s=None)
    runner = Runner()
    with pytest.raises(JobFailedError):
        execute(world, store, runner)
    assert runner.calls == []
    assert playable_row(pg_env, world[4])['failure'] == 'unsupported_input'


@pytest.mark.db
def test_a_missing_original_fails_the_row_as_unreadable_without_a_run(
    world, store, tmp_path
) -> None:
    (tmp_path / 'source' / 'clip.mov').unlink()
    runner = Runner()
    with pytest.raises(JobFailedError) as failed:
        execute(world, store, runner)
    assert failed.value.code == 'source_unreadable'
    assert runner.calls == []


@pytest.mark.db
def test_a_row_replaced_while_the_job_waited_is_left_alone(world, store) -> None:
    pg, _project, _vk, image_id, playable, _ctx = world
    sql(
        pg, 'UPDATE video_playables SET job_id = %s WHERE playable_key = %s', uuid.uuid4(), playable
    )
    runner = Runner()
    assert 'skipped' in execute(world, store, runner)
    assert runner.calls == []
    assert not folder_path(store, image_id, playable).exists()


@pytest.mark.db
def test_a_row_replaced_while_the_job_ran_removes_the_jobs_own_folder(world, store) -> None:
    pg, _project, _vk, image_id, playable, _ctx = world
    runner = Runner()
    runner.on_start = lambda: sql(
        pg, 'DELETE FROM video_playables WHERE playable_key = %s', playable
    )
    execute(world, store, runner)
    assert not folder_path(store, image_id, playable).exists()
    assert playable_row(pg, playable) is None


@pytest.mark.db
def test_a_real_child_writing_hls_piece_by_piece_is_read_while_it_runs(
    world, store, monkeypatch: pytest.MonkeyPatch
) -> None:
    pg, _project, _vk, _video_id, playable, _ctx = world
    monkeypatch.setattr(ffmpeg, 'FFMPEG', str(fake_ffmpeg.PATH))
    monkeypatch.setattr(job_common, 'PROGRESS_EVERY_S', 0.0)
    seen: list[float | None] = []

    def run(argv: list[str], **kwargs: Any) -> ffmpeg.RunResult:
        inner = kwargs['on_progress']

        def spy(seconds: float) -> None:
            inner(seconds)
            seen.append(playable_row(pg, playable)['ready_s'])

        kwargs['on_progress'] = spy
        return ffmpeg.run(['--fake-hls', '3', '--fake-hls-gap', '0.3', *argv], **kwargs)

    outcome = execute(world, store, run)
    assert outcome['ready_s'] == pytest.approx(18.0)
    assert seen == [6.0, 12.0, 18.0]
    assert playable_row(pg, playable)['state'] == 'ready'
