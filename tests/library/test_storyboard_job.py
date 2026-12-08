"""The storyboard job (``services/library/video/storyboard_job.py``): the ffmpeg argv of the sheets, the value it records
and what it does with the files, against a temporary store and a fake ffmpeg (no database: the row's read and write
are replaced).

Sources: ffmpeg-filters "fps", "scale" and "tile" (<https://ffmpeg.org/ffmpeg-filters.html>), ffmpeg-codecs
"skip_frame", ffmpeg-formats "image2" (``-start_number``).
"""

from __future__ import annotations

import contextlib
import shutil
import subprocess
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
from src.domain.video_analysis import STORYBOARD_VERSION
from src.domain.video_codec import facts_of_row
from src.services.library.video import ffmpeg, storyboard_job as job
from src.services.library.video.storyboard_files import cues, layout, recorded


PROJECT_KEY = 7
SRC = Path('/data/source/a.mov')
OUT = Path('/data/store/x/storyboard')


def facts_of(**over: Any) -> Any:
    return facts_of_row(video_row(**{'duration_s': 245.0, **over}))


def value(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


# --- the argv --------------------------------------------------------------------------------


def test_the_key_frames_are_read_before_the_input_and_tiled_ten_by_ten() -> None:
    facts = facts_of()
    grid = layout(facts)
    assert grid is not None
    argv = job.storyboard_argv(facts, grid, SRC, OUT, nvdec=False)
    assert argv.index('-skip_frame') < argv.index('-i')
    assert value(argv, '-skip_frame') == 'nokey'
    assert value(argv, '-vf') == (
        'tpad=stop_mode=clone:stop_duration=120,fps=fps=1/2.000000:start_time=0:eof_action=pass,'
        'scale=160:90,setsar=1,tile=10x10'
    )
    assert value(argv, '-frames:v') == str(grid.sheets) == '2'
    assert value(argv, '-fps_mode') == 'passthrough'
    assert value(argv, '-start_number') == '0'
    assert argv[argv.index('-start_number') - 2 : argv.index('-start_number')] == ['-f', 'image2']
    assert argv[-1] == f'{OUT}/%d.jpg.part'
    assert '-an' in argv
    assert '-hwaccel' not in argv


def _gpu_argv(**over: Any) -> list[str]:
    facts = facts_of(**over)
    grid = layout(facts)
    assert grid is not None
    return job.storyboard_argv(facts, grid, SRC, OUT, nvdec=True)


def test_the_key_frames_of_a_stream_the_card_takes_are_decoded_on_nvdec_and_scaled_on_the_card() -> (
    None
):
    argv = _gpu_argv()
    assert argv[argv.index('-hwaccel') : argv.index('-hwaccel') + 4] == [
        '-hwaccel', 'cuda', '-hwaccel_output_format', 'cuda',
    ]  # fmt: skip
    assert argv.index('-hwaccel') < argv.index('-skip_frame') < argv.index('-i')
    chain = value(argv, '-vf').split(',')
    names = [f.split('=')[0] for f in chain]
    assert chain[names.index('scale_cuda')] == 'scale_cuda=w=160:h=90:format=yuv420p'
    assert names.index('scale_cuda') < names.index('hwdownload') < names.index('fps')
    assert names.index('fps') < names.index('tile')
    assert 'scale' not in names  # no CPU scale
    assert value(argv, '-c:v') == 'mjpeg'  # ffmpeg has no JPEG encoder on the card
    assert '-noautoscale' in argv


def test_an_hdr_sheet_decoded_on_the_card_is_tone_mapped_there_before_the_copy_back() -> None:
    chain = value(_gpu_argv(transfer='hlg', bit_depth=10), '-vf').split(',')
    names = [f.split('=')[0] for f in chain]
    assert names.index('tonemap_cuda') < names.index('scale_cuda') < names.index('hwdownload')
    assert 'tonemapx' not in names


def test_a_quarter_turn_is_applied_on_the_card_for_the_gpu_chain() -> None:
    argv = _gpu_argv(rotation_deg=90)
    assert 'transpose_cuda=dir=clock' in value(argv, '-vf')
    assert '-noautorotate' in argv
    assert 'scale_cuda=w=160:h=284:format=yuv420p' in value(argv, '-vf')


@pytest.mark.parametrize(
    'over',
    [{'codec': 'apch', 'codec_string': 'apch'}, {'codec': 'avc1', 'codec_string': 'avc1.7A001F'}],
)
def test_a_stream_the_card_cannot_decode_takes_the_software_chain(over: dict[str, str]) -> None:
    argv = _gpu_argv(**over)
    assert '-hwaccel' not in argv
    assert 'scale_cuda' not in value(argv, '-vf')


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
    chain = value(job.storyboard_argv(facts, grid, SRC, OUT, nvdec=False), '-vf').split(',')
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


def _ffmpeg(*argv: str) -> bytes:
    """Runs the host's ffmpeg quietly and returns its stdout."""
    done = subprocess.run(
        ['ffmpeg', '-v', 'error', '-y', *argv], capture_output=True, check=True, timeout=60
    )
    return done.stdout


def _tile_luma(sheet: Path, index: int, grid: Any) -> int:
    """The mean luma of tile ``index`` of the first sheet row, read by ffmpeg's crop and scale to one pixel."""
    crop = f'crop={grid.tile_w}:{grid.tile_h}:{index * grid.tile_w}:0,scale=1:1,format=gray'
    return _ffmpeg('-i', str(sheet), '-vf', crop, '-f', 'rawvideo', '-')[0]


@pytest.mark.skipif(shutil.which('ffmpeg') is None, reason='needs the ffmpeg CLI on the PATH')
def test_a_tile_shows_the_frame_at_its_cue_when_the_picture_starts_after_the_sound(
    tmp_path: Path,
) -> None:
    """The cues of the storyboard count from the file's start, as the player and ``ffmpeg -ss`` do (the file's
    start_time is the sound's 0 here). The picture starts at 4 s, dark until 6 s and bright after: tile 1, the cue
    [2 s, 4 s), shows the first frame (the player holds it until the picture starts), and tile 3, [6 s, 8 s), the
    bright one. Without ``start_time=0`` the ``fps`` filter starts its slots at the first frame, 4 s late."""
    raw = tmp_path / 'picture.mp4'
    src = tmp_path / 'late.mp4'
    dark_then_bright = (
        'color=c=0x202020:s=320x180:r=10:d=2[a];color=c=0xe0e0e0:s=320x180:r=10:d=2[b];'
        '[a][b]concat=n=2:v=1'
    )
    _ffmpeg(
        '-f',
        'lavfi',
        '-i',
        dark_then_bright,
        '-c:v',
        'libx264',
        '-g',
        '1',
        '-pix_fmt',
        'yuv420p',
        str(raw),
    )
    _ffmpeg(
        '-itsoffset', '4', '-i', str(raw), '-f', 'lavfi', '-i', 'anullsrc=r=8000:cl=mono',
        '-map', '0:v', '-map', '1:a', '-t', '8', '-c:v', 'copy', '-c:a', 'aac', str(src),
    )  # fmt: skip
    facts = facts_of(container='mp4', duration_s=8.0, width=320, height=180, codec='avc1')
    grid = layout(facts)
    assert grid is not None
    assert grid.interval_s == 2.0
    _ffmpeg(*job.storyboard_argv(facts, grid, src, tmp_path, nvdec=False))
    sheet = tmp_path / '0.jpg.part'
    assert _tile_luma(sheet, 1, grid) < 64
    assert _tile_luma(sheet, 3, grid) > 192


def _tile_edges(sheet: Path, index: int, grid: Any) -> tuple[int, int]:
    """The mean luma of the first and the last two pixel columns of tile ``index`` of the sheet's first row."""
    edges = []
    for x in (index * grid.tile_w, (index + 1) * grid.tile_w - 2):
        crop = f'crop=2:{grid.tile_h}:{x}:0,scale=1:1,format=gray'
        edges.append(_ffmpeg('-i', str(sheet), '-vf', crop, '-f', 'rawvideo', '-')[0])
    return edges[0], edges[1]


@pytest.mark.skipif(shutil.which('ffmpeg') is None, reason='needs the ffmpeg CLI on the PATH')
def test_a_portrait_clip_fills_its_tiles_and_its_cues_name_the_sheets_real_tile_rectangles(
    tmp_path: Path,
) -> None:
    """A phone clip is stored landscape with a quarter-turn display matrix. Its tiles keep the display shape (tall,
    not padded to a landscape box), so no tile has a black bar at its sides, and each cue's ``#xywh`` is a rectangle
    inside the sheet that ffmpeg wrote, of the tile size the row records."""
    raw = tmp_path / 'raw.mp4'
    src = tmp_path / 'portrait.mp4'
    _ffmpeg('-f', 'lavfi', '-i', 'color=c=0xe0e0e0:s=640x360:r=10:d=6', '-c:v', 'libx264', '-g', '1',
            '-pix_fmt', 'yuv420p', str(raw))  # fmt: skip
    _ffmpeg('-display_rotation', '90', '-i', str(raw), '-c', 'copy', str(src))
    facts = facts_of(
        container='mp4', duration_s=6.0, width=640, height=360, rotation_deg=90, codec='avc1'
    )
    grid = layout(facts)
    assert grid is not None
    assert (grid.tile_w, grid.tile_h) == (160, 284)
    _ffmpeg(*job.storyboard_argv(facts, grid, src, tmp_path, nvdec=False))
    sheet = tmp_path / '0.jpg.part'
    probe = subprocess.run(
        ['ffprobe', '-v', 'error', '-show_entries', 'stream=width,height', '-of', 'csv=p=0', str(sheet)],
        capture_output=True, check=True, timeout=60, text=True,
    )  # fmt: skip
    sheet_w, sheet_h = (int(n) for n in probe.stdout.strip().split(','))
    assert (sheet_w, sheet_h) == (10 * grid.tile_w, 10 * grid.tile_h)
    for index in range(grid.tiles):
        left, right = _tile_edges(sheet, index, grid)
        assert min(left, right) > 192, f'tile {index} has a bar: {left}, {right}'
    stored = recorded(job.stored_value(grid, ['k0']))
    assert stored is not None
    for cue in cues(stored[0], 6.0).splitlines():
        if '#xywh=' in cue:
            x, y, w, h = (int(n) for n in cue.rsplit('=', 1)[1].split(','))
            assert (w, h) == (stored[0].tile_w, stored[0].tile_h)
            assert x + w <= sheet_w
            assert y + h <= sheet_h


def test_a_long_video_widens_the_interval_in_the_fps_filter() -> None:
    facts = facts_of(duration_s=3 * 3600.0)
    grid = layout(facts)
    assert grid is not None
    assert f'fps=fps=1/{grid.interval_s:.6f}:start_time=0:eof_action=pass' in value(
        job.storyboard_argv(facts, grid, SRC, OUT, nvdec=False), '-vf'
    )
    assert grid.interval_s == 3 * 3600.0 / 200


def test_a_portrait_video_gets_portrait_tiles() -> None:
    facts = facts_of(rotation_deg=90)
    grid = layout(facts)
    assert grid is not None
    assert 'scale=160:284' in value(job.storyboard_argv(facts, grid, SRC, OUT, nvdec=False), '-vf')


def test_a_file_the_scan_named_no_container_for_is_refused() -> None:
    facts = facts_of(container=None)
    grid = layout(facts)
    assert grid is not None
    with pytest.raises(ffmpeg.InputRefusedError):
        job.storyboard_argv(facts, grid, SRC, OUT, nvdec=False)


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
        self.written: list[tuple[int, dict[str, Any] | None]] = []
        self.argv: list[str] = []
        self.sheets_written = 2
        self.nvdec = True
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

        async def set_storyboard(
            _s: Any, _p: Any, video_key: int, stored: dict[str, Any] | None
        ) -> None:
            self.written.append((video_key, stored))

        monkeypatch.setattr(job, 'bound_job_project', bound)
        monkeypatch.setattr(job.reads, 'video_by_image_id', by_image_id)
        monkeypatch.setattr(job, 'set_storyboard', set_storyboard)

        async def nvdec_proven(_ctx: Any, queue: str) -> bool:
            assert queue == TaskQueues.MEDIA_REMUX  # the worker that runs this job proved it
            return self.nvdec

        monkeypatch.setattr(job.transcode, 'nvdec_proven', nvdec_proven)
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

    assert got == {
        'sheets': 2,
        'tiles': 123,
        'encoder': None,
        'decoder': 'hardware',
        'encoder_fallback': None,
        'decoder_fallback': None,
    }
    assert sorted(p.name for p in world.folder().iterdir()) == ['0.jpg', '1.jpg']
    ((video_key, stored),) = world.written
    assert video_key == 1
    grid = layout(facts_of_row(video_row(duration_s=245.0)))
    assert recorded(stored) == (
        grid,
        [video_keys.storyboard_file(PROJECT_KEY, IMAGE_ID, n) for n in range(2)],
    )


@pytest.mark.asyncio
async def test_a_worker_with_no_nvdec_decodes_in_software_and_the_result_says_why(
    world: World,
) -> None:
    world.nvdec = False
    got = await job.execute(world.ctx, run_ffmpeg=world.run_ffmpeg)  # type: ignore[arg-type]
    assert '-hwaccel' not in world.argv
    assert (got['decoder'], got['decoder_fallback']) == ('cpu', 'no_nvdec')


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
    grid = layout(facts_of_row(video_row(duration_s=245.0)))
    assert grid is not None
    world.video = video_row(
        duration_s=245.0, storyboard=job.stored_value(grid, ['store/a.jpg', 'store/b.jpg'])
    )
    assert 'skipped' in await job.execute(world.ctx, run_ffmpeg=world.run_ffmpeg)  # type: ignore[arg-type]
    assert (world.argv, world.written) == ([], [])


@pytest.mark.asyncio
async def test_a_storyboard_recorded_for_another_grid_is_made_again_and_its_extra_sheets_go(
    world: World,
) -> None:
    """A recorded storyboard is "already made" only for the grid the video's facts give now: one made for
    other facts (another duration, so another tile count) is written again, not skipped, and a sheet the new
    grid does not need is removed with it."""
    old_grid = layout(facts_of_row(video_row(duration_s=245.0)))
    assert old_grid is not None
    old_keys = [video_keys.storyboard_file(PROJECT_KEY, IMAGE_ID, n) for n in range(2)]
    for key in old_keys:
        path = world.store.reserve_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'old')
    world.video = video_row(
        path='source/photos/clip.mov',
        duration_s=30.0,
        storyboard=job.stored_value(old_grid, old_keys),
    )
    world.sheets_written = 1

    got = await job.execute(world.ctx, run_ffmpeg=world.run_ffmpeg)  # type: ignore[arg-type]

    assert (got['sheets'], got['tiles']) == (1, 15)
    (_k, forgotten), (_key, stored) = world.written
    assert forgotten is None  # no track names the old grid's tiles while the sheets are written
    assert recorded(stored) == (layout(facts_of_row(video_row(duration_s=30.0))), old_keys[:1])
    assert sorted(p.name for p in world.folder().iterdir()) == ['0.jpg']
    assert (world.folder() / '0.jpg').read_bytes() == b'jpeg'


@pytest.mark.asyncio
async def test_the_stored_value_carries_the_method_version(world: World) -> None:
    await job.execute(world.ctx, run_ffmpeg=world.run_ffmpeg)  # type: ignore[arg-type]
    ((_key, stored),) = world.written
    assert stored is not None
    assert stored['version'] == STORYBOARD_VERSION


@pytest.mark.asyncio
async def test_a_storyboard_made_by_an_older_method_is_made_again_over_its_sheets(
    world: World,
) -> None:
    """The same grid, but no version (or an older one): not "already made". The old value is forgotten first, the new
    sheets replace the old ones key for key, and no old sheet is left beside them."""
    grid = layout(facts_of_row(video_row(duration_s=245.0)))
    assert grid is not None
    keys = [video_keys.storyboard_file(PROJECT_KEY, IMAGE_ID, n) for n in range(2)]
    for key in keys:
        path = world.store.reserve_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'old')
    old = {**job.stored_value(grid, keys), 'version': '2'}
    world.video = video_row(path='source/photos/clip.mov', duration_s=245.0, storyboard=old)

    got = await job.execute(world.ctx, run_ffmpeg=world.run_ffmpeg)  # type: ignore[arg-type]

    assert got['sheets'] == 2
    (_k, forgotten), (_key, stored) = world.written
    assert forgotten is None
    assert stored is not None
    assert stored['version'] == STORYBOARD_VERSION
    assert sorted(p.name for p in world.folder().iterdir()) == ['0.jpg', '1.jpg']
    assert {(world.folder() / n).read_bytes() for n in ('0.jpg', '1.jpg')} == {b'jpeg'}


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
