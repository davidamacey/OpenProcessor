"""The storyboard job (``services/library/video/storyboard_job.py``): the ffmpeg argv of the sheets, the value it records
and what it does with the files, against a temporary store and a fake ffmpeg (no database: the row's read and write
are replaced).

Sources: ffmpeg-filters "fps", "scale" and "tile" (<https://ffmpeg.org/ffmpeg-filters.html>), ffmpeg-codecs
"skip_frame", ffmpeg-formats "image2" (``-start_number``).
"""

from __future__ import annotations

import contextlib
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from _video_fakes import IMAGE_ID, video_row

from src.clients.hardened_child import RunResult
from src.clients.storage.roots import RootedStore
from src.config.job_kinds import KINDS
from src.config.queue import TaskQueues
from src.config.task_routes import ROUTES
from src.domain import video_keys
from src.domain.job_failure import JobFailedError
from src.services.library.video import ffmpeg, storyboard_job as job
from src.services.library.video.detail import video_facts
from src.services.library.video.storyboard_files import layout, recorded


PROJECT_KEY = 7
SRC = Path('/data/source/a.mov')
OUT = Path('/data/store/x/storyboard')


def facts_of(**over: Any) -> Any:
    return video_facts(video_row(**{'duration_s': 245.0, **over}))


def value(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


# --- the argv --------------------------------------------------------------------------------


def test_the_key_frames_are_read_before_the_input_and_tiled_ten_by_ten() -> None:
    facts = facts_of()
    grid = layout(facts)
    assert grid is not None
    argv = job.storyboard_argv(facts, grid, SRC, OUT)
    assert argv.index('-skip_frame') < argv.index('-i')
    assert value(argv, '-skip_frame') == 'nokey'
    assert value(argv, '-vf') == (
        'tpad=stop_mode=clone:stop_duration=120,fps=fps=1/2.000000:eof_action=pass,'
        'scale=160:90,setsar=1,tile=10x10'
    )
    assert value(argv, '-frames:v') == str(grid.sheets) == '2'
    assert value(argv, '-fps_mode') == 'passthrough'
    assert value(argv, '-start_number') == '0'
    assert argv[argv.index('-start_number') - 2 : argv.index('-start_number')] == ['-f', 'image2']
    assert argv[-1] == f'{OUT}/%d.jpg.part'
    assert '-an' in argv


@pytest.mark.parametrize(
    ('transfer', 'tag'),
    [
        ('pq', 'color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc'),
        ('hlg', 'color_primaries=bt2020:color_trc=arib-std-b67:colorspace=bt2020nc'),
    ],
)
def test_an_hdr_sheet_is_tagged_then_tone_mapped_on_the_cpu_after_the_scale(
    transfer: str, tag: str
) -> None:
    facts = facts_of(transfer=transfer, bit_depth=10)
    grid = layout(facts)
    assert grid is not None
    chain = value(job.storyboard_argv(facts, grid, SRC, OUT), '-vf').split(',')
    assert chain[0] == f'setparams={tag}'
    names = [f.split('=')[0] for f in chain]
    assert (
        names.index('scale') < names.index('tonemapx') < names.index('setsar') < names.index('tile')
    )
    tone_map = chain[names.index('tonemapx')]
    assert tone_map.startswith('tonemapx=format=yuv420p:')
    assert 't=bt709' in tone_map
    assert 'tonemap=bt2390' in tone_map
    assert 'tonemap_cuda' not in ','.join(chain)


def test_a_long_video_widens_the_interval_in_the_fps_filter() -> None:
    facts = facts_of(duration_s=3 * 3600.0)
    grid = layout(facts)
    assert grid is not None
    assert f'fps=fps=1/{grid.interval_s:.6f}:eof_action=pass' in value(
        job.storyboard_argv(facts, grid, SRC, OUT), '-vf'
    )
    assert grid.interval_s == 3 * 3600.0 / 200


def test_a_portrait_video_gets_portrait_tiles() -> None:
    facts = facts_of(rotation_deg=90)
    grid = layout(facts)
    assert grid is not None
    assert 'scale=160:284' in value(job.storyboard_argv(facts, grid, SRC, OUT), '-vf')


def test_a_file_the_scan_named_no_container_for_is_refused() -> None:
    facts = facts_of(container=None)
    grid = layout(facts)
    assert grid is not None
    with pytest.raises(ffmpeg.InputRefusedError):
        job.storyboard_argv(facts, grid, SRC, OUT)


def test_the_recorded_value_reads_back_as_the_grid_and_the_keys_that_were_written() -> None:
    grid = layout(facts_of())
    assert grid is not None
    keys = [video_keys.storyboard_file(PROJECT_KEY, IMAGE_ID, n) for n in range(grid.sheets)]
    got = recorded(job.stored_value(grid, keys))
    assert got == (grid, keys)
    assert keys[1].endswith(f'/{IMAGE_ID.hex}/storyboard/1.jpg')


# --- the job ---------------------------------------------------------------------------------


class World:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        (tmp_path / 'source').mkdir()
        (tmp_path / 'source' / 'clip.mov').write_bytes(b'original')
        self.store = RootedStore({'store': tmp_path / 'store'}, {'photos': tmp_path / 'source'})
        self.video: dict[str, Any] | None = video_row(
            path='source/photos/clip.mov', duration_s=245.0
        )
        self.written: list[tuple[int, dict[str, Any]]] = []
        self.argv: list[str] = []
        self.sheets_written = 2
        self.result = RunResult(0, '', False, False)
        project = uuid.uuid4()

        @contextlib.asynccontextmanager
        async def bound(_ctx: Any) -> Any:
            yield project

        @contextlib.asynccontextmanager
        async def session() -> Any:
            yield 'session'

        async def by_image_id(*_a: Any) -> dict[str, Any] | None:
            return self.video

        async def set_storyboard(_s: Any, _p: Any, video_key: int, stored: dict[str, Any]) -> None:
            self.written.append((video_key, stored))

        monkeypatch.setattr(job, 'bound_job_project', bound)
        monkeypatch.setattr(job.reads, 'video_by_image_id', by_image_id)
        monkeypatch.setattr(job, 'set_storyboard', set_storyboard)
        monkeypatch.setattr(job, 'build_rooted_store', lambda _roots: self.store)
        monkeypatch.setattr(job, 'storage_root_paths', lambda: None)
        monkeypatch.setattr(job, 'current_project_key', lambda: PROJECT_KEY)
        self.ctx = SimpleNamespace(
            project_id=project,
            job_id=uuid.uuid4(),
            params={'image_id': str(IMAGE_ID)},
            session=session,
            cancelled=lambda: False,
        )

    def run_ffmpeg(self, argv: list[str], **_kw: Any) -> RunResult:
        self.argv = argv
        pattern = Path(argv[-1])
        for n in range(self.sheets_written):
            (pattern.parent / f'{n}.jpg.part').write_bytes(b'jpeg')
        return self.result

    def folder(self) -> Path:
        key = video_keys.storyboard_folder(PROJECT_KEY, IMAGE_ID)
        return self.store.local_path_for(key)


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    return World(tmp_path, monkeypatch)


@pytest.mark.asyncio
async def test_the_job_commits_every_sheet_and_records_the_grid_and_the_keys(world: World) -> None:
    got = await job.execute(world.ctx, run_ffmpeg=world.run_ffmpeg)  # type: ignore[arg-type]

    assert got == {'sheets': 2, 'tiles': 123}
    assert sorted(p.name for p in world.folder().iterdir()) == ['0.jpg', '1.jpg']
    ((video_key, stored),) = world.written
    assert video_key == 1
    grid = layout(video_facts(video_row(duration_s=245.0)))
    assert recorded(stored) == (
        grid,
        [video_keys.storyboard_file(PROJECT_KEY, IMAGE_ID, n) for n in range(2)],
    )


@pytest.mark.asyncio
async def test_a_run_that_wrote_fewer_sheets_than_the_grid_records_nothing_and_leaves_no_file(
    world: World,
) -> None:
    world.sheets_written = 1
    with pytest.raises(JobFailedError) as failed:
        await job.execute(world.ctx, run_ffmpeg=world.run_ffmpeg)  # type: ignore[arg-type]
    assert failed.value.code == 'unsupported_input'
    assert world.written == []
    assert not world.folder().exists()


@pytest.mark.asyncio
async def test_a_failed_ffmpeg_is_a_closed_reason_and_leaves_no_file(world: World) -> None:
    world.result = RunResult(1, 'No space left on device', False, False)
    with pytest.raises(JobFailedError) as failed:
        await job.execute(world.ctx, run_ffmpeg=world.run_ffmpeg)  # type: ignore[arg-type]
    assert failed.value.code == 'out_of_space'
    assert world.written == []
    assert not world.folder().exists()


@pytest.mark.asyncio
async def test_a_video_the_library_does_not_hold_or_that_has_its_storyboard_is_skipped(
    world: World,
) -> None:
    world.video = None
    assert 'skipped' in await job.execute(world.ctx, run_ffmpeg=world.run_ffmpeg)  # type: ignore[arg-type]
    grid = layout(video_facts(video_row(duration_s=245.0)))
    assert grid is not None
    world.video = video_row(
        duration_s=245.0, storyboard=job.stored_value(grid, ['store/a.jpg', 'store/b.jpg'])
    )
    assert 'skipped' in await job.execute(world.ctx, run_ffmpeg=world.run_ffmpeg)  # type: ignore[arg-type]
    assert (world.argv, world.written) == ([], [])


@pytest.mark.asyncio
async def test_a_video_with_no_duration_has_no_grid_and_fails(world: World) -> None:
    world.video = video_row(duration_s=None, path='source/photos/clip.mov')
    with pytest.raises(JobFailedError) as failed:
        await job.execute(world.ctx, run_ffmpeg=world.run_ffmpeg)  # type: ignore[arg-type]
    assert failed.value.code == 'unsupported_input'


def test_the_storyboard_kind_runs_on_the_media_queue_one_at_a_time_per_video() -> None:
    kind = KINDS[job.KIND]
    assert kind.queue == TaskQueues.MEDIA_REMUX
    assert (kind.project_scope, kind.exclusive_group, kind.exclusive_scope) == (
        'project',
        job.KIND,
        'image_id',
    )
    assert ROUTES[kind.task_name] == kind.queue
