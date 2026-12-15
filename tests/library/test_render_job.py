"""The render job end to end with the database, the engine and the store faked and FFmpeg real.

A 3-photo timeline is cut, drawn, graphed and encoded on the CPU; the job writes the member rows, the
file at its key and marks the row. ``ffmpeg.run`` is replaced by an adapter that runs the host's FFmpeg
with the same arguments (the hardened launcher needs ``/opt/ffmpeg``, which only the render image has;
FFmpeg before 7.0 has no ``-/filter_complex``, so the adapter inlines the graph the way
``test_render_graph_ffmpeg.py`` does). The coordinator also runs it inside the built render image.
"""

from __future__ import annotations

import asyncio
import re
import shutil
import subprocess
import uuid
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from PIL import Image

from src.config.project_context import current_project
from src.db.repos import music_tracks, renders
from src.db.repos.photos import PhotoRow
from src.domain.job_failure import JobFailedError
from src.domain.memory_timeline import EndCard, Motion, Shot, ShotClip, Timeline, TitleCard
from src.domain.video_codec import VideoFacts
from src.services.curation.derived_files import DerivedBusyError
from src.services.library.memories.eligibility import Eligibility, EligibilityError
from src.services.library.render import render_job
from src.services.library.video import ffmpeg
from tests._fake_args import fake_job_context, present


if TYPE_CHECKING:
    from src.clients.storage.roots import RootedStore
    from src.domain.memory_timeline import Music
    from src.schemas.curation.library_timeline import Transition


pytestmark = [
    pytest.mark.skipif(shutil.which('ffmpeg') is None, reason='no ffmpeg on this host'),
    pytest.mark.unbound,  # a worker has no request: the handler must bind the project itself
]

PROJECT = uuid.uuid4()
RENDER_ID = uuid.uuid4()
RENDER_KEY = 7
SLUG = 'home'
IDS = [str(uuid.uuid4()) for _ in range(3)]
PHOTO_KEYS = {IDS[0]: 11, IDS[1]: 12, IDS[2]: 13}
FROM = (0.0, 0.0, 0.8, 0.8)  # 16:9 of a 16:9 photo
TO = (0.1, 0.1, 0.9, 0.9)


def _shot(index: int, start_s: float, transition: Transition) -> Shot:
    return Shot(
        image_id=IDS[index],
        start_s=start_s,
        duration_s=1.0,
        transition=transition,
        transition_s=0.4 if transition == 'dissolve' else 0.0,
        motion=Motion(FROM, TO),
        chapter_title='Day one' if index == 0 else None,
        caption='By the harbour' if index == 1 else None,
    )


def _timeline(music_track_id: str | None = None) -> Timeline:
    return Timeline(
        preset='landscape_1080p',
        fps=30,
        music=cast(
            'Music | None',
            None
            if music_track_id is None
            else SimpleNamespace(
                track_id=music_track_id, start_s=0.0, gain_db=-3.0, fade_in_s=0.5, fade_out_s=0.5
            ),
        ),
        title_card=TitleCard('Summer', 'Seaside', 1.0),
        items=(_shot(0, 1.0, 'dissolve'), _shot(1, 2.0, 'cut'), _shot(2, 3.0, 'cut')),
        end_card=EndCard(('Music: Nocturne by A. Dunn, CC BY 4.0',), 1.0),
    )


class FakeStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.deleted: list[str] = []

    def local_path_for(self, key: str, *, write: bool = False) -> Path:
        return self.root / key

    def remote(self, _root: str) -> bool:
        return False

    def reserve_path(self, key: str) -> Path:
        path = self.root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def commit(self, part_key: str, final_key: str) -> None:
        (self.root / part_key).rename(self.root / final_key)

    def delete_prefix(self, key: str) -> int:
        self.deleted.append(key)
        path = self.root / key
        if path.is_file():
            path.unlink()
        return 1


class World:
    """The faked database and engine, and what the job did to them."""

    def __init__(self, tmp: Path) -> None:
        self.store = FakeStore(tmp / 'projects')
        self.timeline = _timeline()
        self.status = 'queued'
        self.eligible = set(PHOTO_KEYS.values())
        self.rules = Eligibility(('s.stands_for_the_rules',))
        self.rules_unreadable = False
        self.members: list[int] = []
        self.done: dict[str, Any] | None = None
        self.failed = False
        self.progress: list[tuple[int, str | None, dict[str, Any]]] = []
        self.track: music_tracks.TrackFile | None = None
        self.busy = False
        self.cut: list[int] = []
        self.videos: set[str] = set()
        self.nvdec = False
        self.codec = ('avc1', 'avc1.640028')
        self.runs: list[list[str]] = []
        self.run_results: list[ffmpeg.RunResult] = []
        self.real_ffmpeg = True
        self.pictures = tmp / 'pictures'
        self.pictures.mkdir()
        for name in ('a', 'b', 'c'):
            Image.new(
                'RGB',
                (1440, 810),
                {'a': (200, 60, 60), 'b': (60, 200, 60), 'c': (60, 60, 200)}[name],
            ).save(self.pictures / f'{name}.png')


def _facts(codec: tuple[str, str]) -> VideoFacts:
    return VideoFacts(
        container='mov', codec=codec[0], codec_string=codec[1], audio_codec='aac', bit_depth=8,
        transfer=None, width=640, height=360, rotation_deg=0, frame_rate=25.0, size_bytes=1000,
        duration_s=4.0,
    )  # fmt: skip


def _photo(image_id: str, *, video: bool = False) -> PhotoRow:
    return PhotoRow(
        PHOTO_KEYS[image_id],
        image_id,
        b'\x00' * 16,
        None,
        f'source/{image_id}.{"mov" if video else "jpg"}',
        1000,
        1600,
        900,
        0,
        'present',
        'gpu',
        'folder',
    )


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, job_registry: Any) -> World:
    state = World(tmp_path)

    async def load(_s: Any, _p: Any, _id: Any) -> renders.RenderToDo:
        return renders.RenderToDo(
            RENDER_KEY, 3, state.timeline.as_document(), state.timeline.preset, state.status
        )

    async def mark_running(_s: Any, _k: int) -> bool:
        return True

    async def replace_members(_s: Any, _p: Any, _k: int, keys: list[int]) -> None:
        state.members = sorted(set(keys))

    async def mark_done(_s: Any, _k: int, **fields: Any) -> bool:
        state.done = fields
        return True

    async def mark_failed(_s: Any, _k: int) -> None:
        state.failed = True

    async def file_of(_s: Any, _p: Any, _id: Any) -> music_tracks.TrackFile | None:
        return state.track

    async def keys_by_id(_s: Any, _p: Any, ids: list[str]) -> dict[str, int]:
        return {i: PHOTO_KEYS[i] for i in ids}

    async def eligible(
        _s: Any, _p: Any, e: Eligibility, keys: list[int], memory_key: int
    ) -> set[int]:
        assert e is state.rules
        assert memory_key == 3  # the render's memory, whose members they are
        return set(keys) & state.eligible

    async def rules(_s: Any, _p: Any) -> Eligibility:
        current_project()  # the real one reads the bound project's config: ProjectNotBoundError if unbound
        if state.rules_unreadable:
            raise EligibilityError('the stored culling profile cannot be read')
        return state.rules

    @asynccontextmanager
    async def plain_session() -> Any:
        yield None

    async def load_photos(_s: Any, _p: Any, keys: Any) -> list[PhotoRow]:
        return [_photo(i, video=i in state.videos) for i, k in PHOTO_KEYS.items() if k in set(keys)]

    async def clip_facts(_s: Any, _p: Any, keys: Any) -> dict[int, VideoFacts]:
        found = {PHOTO_KEYS[i] for i in state.videos}
        return {k: _facts(state.codec) for k in keys if k in found}

    async def shot_files(wants: list[Any], _preset: str, _fetch: Any = None) -> list[Path]:
        if state.busy:
            raise DerivedBusyError('busy')
        state.cut.append(len(wants))
        return [state.pictures / f'{"abc"[i % 3]}.png' for i, _ in enumerate(wants)]

    for name, fn in (
        ('load', load),
        ('mark_running', mark_running),
        ('replace_members', replace_members),
        ('mark_done', mark_done),
        ('mark_failed', mark_failed),
    ):
        monkeypatch.setattr(renders, name, fn)
    monkeypatch.setattr(music_tracks, 'file_of', file_of)
    monkeypatch.setattr(render_job, 'photo_keys_by_image_id', keys_by_id)
    monkeypatch.setattr(render_job, 'eligible_photo_keys', eligible)
    monkeypatch.setattr(render_job, 'eligibility', rules)
    monkeypatch.setattr(render_job, 'async_session_factory', lambda: plain_session)
    monkeypatch.setattr(render_job, 'load_photos', load_photos)
    monkeypatch.setattr(render_job, 'shot_files', shot_files)
    monkeypatch.setattr(render_job, 'build_rooted_store', lambda _paths: state.store)
    monkeypatch.setattr(render_job, 'storage_root_paths', lambda: None)
    monkeypatch.setattr(render_job, 'process_encoder', lambda: 'cpu')
    monkeypatch.setattr(render_job, 'process_nvdec', lambda: state.nvdec)
    monkeypatch.setattr(render_job.video_reads, 'facts_by_photo_keys', clip_facts)
    monkeypatch.setattr(ffmpeg, 'run', lambda argv, **kw: _run_ffmpeg(state, argv))
    return state


def _major() -> int:
    banner = subprocess.run(
        ['ffmpeg', '-version'], capture_output=True, text=True, check=False
    ).stdout
    found = re.search(r'ffmpeg version n?(\d+)', banner)
    return int(found.group(1)) if found else 0


def _run_ffmpeg(state: World, argv: list[str]) -> ffmpeg.RunResult:
    state.runs.append(argv)
    if state.run_results:
        result = state.run_results.pop(0)
        if result.ok:
            Path(argv[-1]).write_bytes(b'mp4')
        return result
    command = ['ffmpeg', '-v', 'error', '-nostdin', *argv]
    if _major() < 7:
        at = command.index('-/filter_complex')
        text = Path(command[at + 1]).read_text(encoding='utf-8')
        command[at : at + 2] = ['-filter_complex', text]
    done = subprocess.run(command, capture_output=True, text=True, timeout=300, check=False)
    return ffmpeg.RunResult(done.returncode, done.stderr, False, False)


def _ctx(state: World) -> SimpleNamespace:
    @asynccontextmanager
    async def session() -> Any:
        yield None

    async def progress(
        done: int,
        total: int | None = None,
        stage: str | None = None,
        counters: Any = None,
        *,
        force: bool = False,
    ) -> None:
        state.progress.append((done, stage, dict(counters or {})))

    return SimpleNamespace(
        job_id=uuid.uuid4(),
        project_id=PROJECT,
        project_slug=SLUG,
        params={'render_id': str(RENDER_ID)},
        session=session,
        progress=progress,
        cancelled=lambda: False,
    )


def _run_job(state: World) -> dict[str, Any]:
    return asyncio.run(render_job.run(fake_job_context(_ctx(state))))


def _final_key() -> str:
    return render_job.output_keys(SLUG, RENDER_ID)[1]


def test_a_three_photo_timeline_is_encoded_stored_and_marked_done(world: World) -> None:
    result = _run_job(world)
    final = world.store.root / _final_key()
    assert final.is_file()
    assert not (world.store.root / render_job.output_keys(SLUG, RENDER_ID)[0]).exists()
    assert world.members == [11, 12, 13]
    assert world.done == {
        'output_key': _final_key(),
        'duration_s': pytest.approx(5.0),
        'size_bytes': final.stat().st_size,
    }
    assert result['encoder'] == 'cpu'
    assert result['shots'] == 3
    probe = subprocess.run(
        [
            'ffprobe',
            '-v',
            'error',
            '-show_entries',
            'format=duration:stream=codec_name,width',
            '-of',
            'default=nw=1',
            str(final),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert 'codec_name=h264' in probe.stdout
    assert 'width=1920' in probe.stdout
    duration = float(present(re.search(r'duration=([\d.]+)', probe.stdout)).group(1))
    assert duration == pytest.approx(5.0, abs=0.2)
    assert any(c.get('encoder') == 'cpu' for _, _, c in world.progress)
    assert not world.failed


def test_the_arguments_the_job_runs_allow_only_the_file_protocol_and_write_the_part_file(
    world: World,
) -> None:
    _run_job(world)
    [argv] = world.runs
    inputs = argv.count('-i')  # 3 shots, a card each, two captions
    assert inputs >= 5
    assert argv.count('-protocol_whitelist') == inputs
    assert argv[-1].endswith(f'{RENDER_ID}.part.mp4')
    assert 'libx264' in argv


def test_a_photo_a_rule_now_hides_is_dropped_and_the_members_are_the_rest(world: World) -> None:
    world.eligible = {11, 13}
    world.run_results = [ffmpeg.RunResult(0, '', False, False)]
    result = _run_job(world)
    assert world.members == [11, 13]
    assert result['shots'] == 2
    assert not world.failed


def test_a_render_with_no_allowed_photo_fails_without_a_file(world: World) -> None:
    world.eligible = set()
    with pytest.raises(JobFailedError) as caught:
        _run_job(world)
    assert caught.value.code == 'no_photos'
    assert world.failed
    assert world.runs == []
    assert world.done is None


def test_a_render_fails_closed_when_the_librarys_rules_cannot_be_read(world: World) -> None:
    world.rules_unreadable = True
    with pytest.raises(JobFailedError) as caught:
        _run_job(world)
    assert caught.value.code == 'rules_unreadable'
    assert world.failed
    assert world.runs == []
    assert world.members == []


def test_a_busy_engine_fails_the_render_with_a_code_the_person_can_act_on(world: World) -> None:
    world.busy = True
    with pytest.raises(JobFailedError) as caught:
        _run_job(world)
    assert caught.value.code == 'engine_busy'
    assert world.failed


def test_a_deleted_track_fails_the_render_instead_of_making_it_silent(world: World) -> None:
    world.timeline = _timeline(music_track_id=str(uuid.uuid4()))
    world.track = None
    with pytest.raises(JobFailedError) as caught:
        _run_job(world)
    assert caught.value.code == 'music_missing'
    assert world.failed


def test_an_ffmpeg_failure_marks_the_row_failed_and_removes_the_part_file(world: World) -> None:
    world.run_results = [ffmpeg.RunResult(1, 'x.png: No such file or directory', False, False)]
    with pytest.raises(JobFailedError) as caught:
        _run_job(world)
    assert caught.value.code == 'source_unreadable'
    assert world.failed
    assert render_job.output_keys(SLUG, RENDER_ID)[0] in world.store.deleted
    assert world.done is None


def test_nvenc_that_cannot_open_a_session_is_retried_once_on_the_cpu(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(render_job, 'process_encoder', lambda: 'hardware')
    world.run_results = [
        ffmpeg.RunResult(1, 'OpenEncodeSessionEx failed: out of memory', False, False),
        ffmpeg.RunResult(0, '', False, False),
    ]
    result = _run_job(world)
    assert result['encoder'] == 'cpu'
    assert result['encoder_fallback'] == 'nvenc_open_failed'
    assert 'h264_nvenc' in world.runs[0]
    assert 'libx264' in world.runs[1]


def test_a_render_that_already_ended_is_not_run_again(world: World) -> None:
    world.status = 'done'
    result = _run_job(world)
    assert result == {'skipped': 'the render is done'}
    assert world.runs == []


def test_a_photo_row_becomes_the_derived_photo_the_engine_reads(tmp_path: Path) -> None:
    class Store:
        def local_path_for(self, key: str) -> Path:
            return tmp_path / key

    row = _photo(IDS[0])
    got = render_job.derived_of_row(row, cast('RootedStore', Store()))
    assert got.image_id == IDS[0]
    assert got.image_path == str(tmp_path / f'source/{IDS[0]}.jpg')
    assert got.storage_key == f'source/{IDS[0]}.jpg'
    assert got.content is None  # a photo with no content hash yet


def _with_a_clip(world: World, *, clip_of: str | None = None) -> Path:
    """The second shot of the timeline plays a span of a video (its file is made in the faked store)."""
    world.videos = {IDS[1]}
    video = world.store.root / f'source/{IDS[1]}.mov'
    video.parent.mkdir(parents=True, exist_ok=True)
    made = subprocess.run(
        [
            'ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'testsrc2=size=640x360:rate=25:duration=4',
            '-f', 'lavfi', '-i', 'sine=frequency=1000:duration=4', '-c:v', 'libx264',
            '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-shortest', str(video),
        ],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert made.returncode == 0, made.stderr
    first, second, third = world.timeline.items
    clip = ShotClip(clip_of or IDS[1], 1.0, 2.0, True)
    world.timeline = Timeline(
        preset=world.timeline.preset,
        fps=world.timeline.fps,
        music=None,
        title_card=world.timeline.title_card,
        items=(first, replace(second, clip=clip), third),
        end_card=world.timeline.end_card,
    )
    return video


def test_a_clip_shot_reads_its_video_and_the_engine_cuts_only_the_stills(world: World) -> None:
    _with_a_clip(world)
    result = _run_job(world)
    assert world.cut == [2]  # the two stills; nothing is asked of the engine for the clip
    [argv] = world.runs
    at = argv.index('-ss')
    assert argv[at + 1 : at + 4] == ['1', '-t', '1']
    assert argv[argv.index(f'{world.store.root}/source/{IDS[1]}.mov') - 1] == '-i'
    assert world.members == [11, 12, 13]  # the video's photo is the clip's member row
    assert result['shots'] == 3
    assert not world.failed


def _decoded_run(
    world: World, *, nvdec: bool, codec: tuple[str, str] | None = None
) -> dict[str, Any]:
    _with_a_clip(world)
    world.nvdec = nvdec
    if codec is not None:
        world.codec = codec
    world.run_results = [ffmpeg.RunResult(0, '', False, False)]
    return _run_job(world)


def test_a_clip_the_card_takes_is_decoded_on_nvdec_and_the_result_says_so(world: World) -> None:
    result = _decoded_run(world, nvdec=True)
    [argv] = world.runs
    clip_input = argv.index('-hwaccel')
    assert argv[clip_input : clip_input + 2] == ['-hwaccel', 'cuda']
    assert '-hwaccel_output_format' not in argv  # the render's filter graph runs on the CPU
    assert clip_input < argv.index('-ss')
    assert argv.count('-hwaccel') == 1  # the stills are pictures, not video
    assert result['decoder'] == 'hardware'
    assert result['decoder_fallback'] is None


@pytest.mark.parametrize(
    ('nvdec', 'codec', 'reason'),
    [
        (False, None, 'no_nvdec'),
        (True, ('apch', 'apch'), 'codec_not_decodable'),
        (True, ('avc1', 'avc1.7A001F'), 'codec_not_decodable'),
    ],
)
def test_a_clip_the_card_cannot_decode_is_decoded_in_software_with_the_reason_recorded(
    world: World, nvdec: bool, codec: tuple[str, str] | None, reason: str
) -> None:
    result = _decoded_run(world, nvdec=nvdec, codec=codec)
    assert '-hwaccel' not in world.runs[0]
    assert result['decoder'] == 'cpu'
    assert result['decoder_fallback'] == reason
    done = [c for _, stage, c in world.progress if stage == 'done']
    assert done[0]['decoder_fallback'] == reason


def test_a_render_with_no_clip_has_no_decoder_to_record(world: World) -> None:
    world.run_results = [ffmpeg.RunResult(0, '', False, False)]
    result = _run_job(world)
    assert result['decoder'] is None
    assert result['decoder_fallback'] is None
    assert result['encoder_fallback'] == 'no_nvenc'


def test_a_clip_that_names_another_video_than_its_shot_fails_the_render(world: World) -> None:
    _with_a_clip(world, clip_of=IDS[2])
    with pytest.raises(JobFailedError) as caught:
        _run_job(world)
    assert caught.value.code == 'photo_unreadable'
    assert world.runs == []


def test_a_clip_whose_video_is_no_longer_eligible_is_dropped_like_a_photo(world: World) -> None:
    _with_a_clip(world)
    world.eligible = {11, 13}
    world.run_results = [ffmpeg.RunResult(0, '', False, False)]
    result = _run_job(world)
    assert world.members == [11, 13]
    assert result['shots'] == 2
    assert world.cut == [2]
