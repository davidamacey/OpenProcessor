"""The remux: its argv, its job body (against a database) and its job kind."""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Any

import pytest
from _playables import FakeJobContext, playable_row, seed_playable, seed_video
from fixtures.job_rows import make_project, sql

from src.clients.storage.roots import RootedStore
from src.config.job_kinds import KINDS
from src.config.queue import TaskQueues
from src.domain import video_keys
from src.domain.job_failure import JobFailedError
from src.domain.video_codec import VideoFacts
from src.services.library.video import ffmpeg, remux


def facts(**overrides: Any) -> VideoFacts:
    values: dict[str, Any] = {
        'container': 'mov',
        'codec': 'hev1',
        'codec_string': 'hev1.1.6.L93.B0',
        'audio_codec': 'mp4a.40.2',
        'bit_depth': 8,
        'transfer': 'sdr',
        'width': 1920,
        'height': 1080,
        'rotation_deg': 0,
        'frame_rate': 30.0,
        'size_bytes': 5_000_000,
        'duration_s': 60.0,
    }
    values.update(overrides)
    return VideoFacts(**values)


SRC = Path('/data/source/a.mov')
DST = Path('/data/store/x/remux.mp4.part')


def test_hev1_with_aac_copies_both_streams_and_retags_the_video() -> None:
    argv = remux.remux_argv(facts(), SRC, DST)
    assert argv == [
        '-y',
        '-protocol_whitelist', 'file', '-f', 'mov', '-i', '/data/source/a.mov',
        '-map', '0:v:0', '-map', '0:a:0?',
        '-c:v', 'copy', '-tag:v', 'hvc1', '-c:a', 'copy',
        '-movflags', '+faststart', '-f', 'mp4', '/data/store/x/remux.mp4.part',
    ]  # fmt: skip


def test_h264_with_pcm_sound_copies_the_picture_and_encodes_aac() -> None:
    argv = remux.remux_argv(
        facts(codec='avc1', codec_string='avc1.640028', audio_codec='lpcm'), SRC, DST
    )
    assert '-tag:v' not in argv
    assert argv[argv.index('-c:v') + 1] == 'copy'
    assert argv[argv.index('-c:a') : argv.index('-c:a') + 4] == ['-c:a', 'aac', '-b:a', '192k']


def test_a_silent_video_copies_nothing_it_does_not_have() -> None:
    argv = remux.remux_argv(facts(audio_codec=None, codec='avc1'), SRC, DST)
    assert argv[argv.index('-c:a') + 1] == 'copy'


def test_every_remux_argv_forces_the_demuxer_and_the_file_protocol_before_the_input() -> None:
    argv = remux.remux_argv(facts(container='mp4'), SRC, DST)
    assert argv.index('-protocol_whitelist') < argv.index('-f') < argv.index('-i')
    assert argv[argv.index('-protocol_whitelist') + 1] == 'file'
    assert argv[argv.index('-f') + 1] == 'mov'
    assert 'enable_drefs' not in ' '.join(argv)


def test_a_null_container_is_refused_before_an_argv_exists() -> None:
    with pytest.raises(ffmpeg.InputRefusedError):
        remux.remux_argv(facts(container=None), SRC, DST)


def test_the_timeout_is_a_minute_plus_a_minute_per_gigabyte_below_the_soft_limit() -> None:
    assert remux.remux_timeout_s(0) == 60
    assert remux.remux_timeout_s(2 * 1024**3) == pytest.approx(180)
    assert remux.remux_timeout_s(500 * 1024**3) == remux.SOFT_LIMIT_S - remux.LIMIT_MARGIN_S
    assert remux.remux_timeout_s(None) == 60


def test_the_remux_kind_is_on_its_own_media_queue_with_its_own_exclusive_group() -> None:
    kind = KINDS['library_video_remux']
    assert kind.queue == TaskQueues.MEDIA_REMUX
    assert kind.gpu_affinity == 'none'
    assert (kind.exclusive_group, kind.exclusive_scope) == ('library_video_remux', 'image_id')
    assert kind.project_scope == 'project'
    assert kind.soft_limit_s == 1800
    assert kind.hard_limit_s == 2100
    assert kind.max_queue_wait_s == 900
    assert kind.soft_limit_s == remux.SOFT_LIMIT_S


# --- the job body, against a database -----------------------------------------------------------

PROJECT_KEY = 7


class Runner:
    """Stands in for ``ffmpeg.run``: writes the output the argv names, then returns ``result``."""

    def __init__(self, result: ffmpeg.RunResult | None = None, *, write: bool = True) -> None:
        self.result = result or ffmpeg.RunResult(0, '', False, False)
        self.write = write
        self.calls: list[dict[str, Any]] = []

    def __call__(self, argv: list[str], **kwargs: Any) -> ffmpeg.RunResult:
        self.calls.append({'argv': argv, **kwargs})
        if self.write:
            Path(argv[-1]).write_bytes(b'0123456789')
        return self.result


@pytest.fixture
def store(tmp_path: Path) -> RootedStore:
    (tmp_path / 'source').mkdir()
    (tmp_path / 'source' / 'clip.mov').write_bytes(b'original')
    return RootedStore({'store': tmp_path / 'store'}, {'photos': tmp_path / 'source'})


@pytest.fixture
def world(pg_env, bound_async_engine):
    """A project, one scanned HEVC clip with PCM sound and its preparing row with a job id."""
    pg = pg_env
    project = make_project(pg)
    job_id = uuid.uuid4()
    photo_key, image_id = seed_video(pg, project)
    playable = seed_playable(pg, project, photo_key, job_id=job_id)
    ctx = FakeJobContext(project, job_id, {'image_id': str(image_id), 'mode': 'remux'})
    return pg, project, photo_key, image_id, playable, ctx


def folder_path(store: RootedStore, image_id: uuid.UUID, playable: int) -> Path:
    key = video_keys.playable_folder(PROJECT_KEY, image_id, 'remux', playable)
    return store.local_path_for(key)


def execute(world: Any, store: RootedStore, runner: Runner) -> Any:
    ctx = world[5]
    return asyncio.run(remux.execute(ctx, project_key=PROJECT_KEY, store=store, run_ffmpeg=runner))


@pytest.mark.db
def test_a_remux_is_written_to_a_part_file_renamed_and_the_row_is_ready(world, store) -> None:
    pg, _project, _vk, image_id, playable, _ctx = world
    runner = Runner()
    outcome = execute(world, store, runner)
    folder = folder_path(store, image_id, playable)
    assert sorted(p.name for p in folder.iterdir()) == ['remux.mp4']
    assert outcome == {'bytes': 10, 'ready_s': 60.0}
    assert playable_row(pg, playable) | {} == {
        'state': 'ready', 'failure': None, 'bytes': 10, 'ready_s': 60.0, 'job_id': world[5].job_id,
    }  # fmt: skip
    call = runner.calls[0]
    assert call['argv'][-1].endswith(f'remux-{playable}/remux.mp4.part')
    assert call['timeout_s'] == pytest.approx(60 + 60 * 5_000_000 / 1024**3)


@pytest.mark.db
def test_a_failed_run_removes_the_folder_stores_a_closed_reason_and_fails_the_job(
    world, store
) -> None:
    pg, _project, _vk, image_id, playable, _ctx = world
    stderr = 'x.mov: Invalid data found when processing input /data/store/projects/7/secret'
    runner = Runner(ffmpeg.RunResult(1, stderr, False, False))
    with pytest.raises(JobFailedError) as failed:
        execute(world, store, runner)
    assert failed.value.code == 'unsupported_input'
    assert '/' not in str(failed.value)
    assert not folder_path(store, image_id, playable).exists()
    row = playable_row(pg, playable)
    assert (row['state'], row['failure'], row['bytes']) == ('failed', 'unsupported_input', 0)


@pytest.mark.db
def test_a_null_container_fails_the_row_before_ffmpeg_starts(
    pg_env, bound_async_engine, store
) -> None:
    project = make_project(pg_env)
    job_id = uuid.uuid4()
    photo_key, image_id = seed_video(pg_env, project, container=None)
    playable = seed_playable(pg_env, project, photo_key, job_id=job_id)
    ctx = FakeJobContext(project, job_id, {'image_id': str(image_id)})
    runner = Runner()
    with pytest.raises(JobFailedError):
        asyncio.run(remux.execute(ctx, project_key=PROJECT_KEY, store=store, run_ffmpeg=runner))
    assert runner.calls == []
    assert playable_row(pg_env, playable)['failure'] == 'unsupported_input'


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
    assert playable_row(world[0], world[4])['failure'] == 'source_unreadable'


@pytest.mark.db
def test_a_cancelled_run_ends_the_job_quietly_and_removes_the_folder(world, store) -> None:
    pg, _project, _vk, image_id, playable, _ctx = world
    runner = Runner(ffmpeg.RunResult(-15, '', False, True))
    assert execute(world, store, runner) == {'cancelled': True}
    assert not folder_path(store, image_id, playable).exists()
    assert playable_row(pg, playable)['failure'] == 'cancelled'


@pytest.mark.db
def test_a_timeout_is_stored_as_timeout(world, store) -> None:
    with pytest.raises(JobFailedError) as failed:
        execute(world, store, Runner(ffmpeg.RunResult(-15, '', True, False)))
    assert failed.value.code == 'timeout'


@pytest.mark.db
def test_a_row_replaced_while_the_job_waited_is_left_alone(world, store) -> None:
    pg, _project, _vk, image_id, playable, _ctx = world
    sql(
        pg, 'UPDATE video_playables SET job_id = %s WHERE playable_key = %s', uuid.uuid4(), playable
    )
    runner = Runner()
    assert 'skipped' in execute(world, store, runner)
    assert runner.calls == []
    assert playable_row(pg, playable)['state'] == 'preparing'
    assert not folder_path(store, image_id, playable).exists()


@pytest.mark.db
def test_the_runner_is_given_the_jobs_cancel_flag(world, store) -> None:
    runner = Runner()
    execute(world, store, runner)
    assert runner.calls[0]['cancelled']() is False


@pytest.mark.db
def test_a_remux_whose_row_was_replaced_while_it_ran_removes_its_own_folder(world, store) -> None:
    pg, _project, _vk, image_id, playable, _ctx = world

    class Replacing(Runner):
        def __call__(self, argv: list[str], **kwargs: Any) -> ffmpeg.RunResult:
            result = super().__call__(argv, **kwargs)
            sql(pg, 'DELETE FROM video_playables WHERE playable_key = %s', playable)
            return result

    execute(world, store, Replacing())
    assert not folder_path(store, image_id, playable).exists()
    assert playable_row(pg, playable) is None
