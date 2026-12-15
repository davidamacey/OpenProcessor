"""The job ``privacy_video_burn`` with a stubbed engine (plan 15 section 4.11).

The rows, the boxes, the worker's capabilities and ffmpeg are stood in for; the plan, the post-check and the store
staging are the real ones. A segment run commits the joined file; a failed check falls back to the full path with
``join_check_failed``; a moved box revision or ledger stamp supersedes the copy; a job delivered again reuses the
parts its checkpoint lists; a worker without NVENC, or an encoder that will not open, fails the copy with
``encoder_unavailable``; nothing reaches the copy's key before the check passed.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime as dt
import hashlib
import shutil
import uuid
from fractions import Fraction
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.db.repos.outbound_copies import CopyRow
from src.db.repos.photo_reads import PhotoSource
from src.domain import outbound_keys
from src.domain.h264_nal import AvcConfig
from src.domain.redaction_track import Sample, TrackSamples
from src.domain.video_burn import BURN_RECIPE, Packet, StreamFacts
from src.services.privacy import outbound
from src.services.privacy.video_burn import job
from src.services.privacy.video_burn.probe import BurnRunError, Probe


if TYPE_CHECKING:
    from pathlib import Path


pytestmark = pytest.mark.asyncio

PROJECT = uuid.uuid4()
IMAGE = 'b' * 32
PHOTO = PhotoSource(9, IMAGE, 'store/v', 10, 'ab' * 8, 'cd' * 32, 1920, 1080, media_kind='video')
STYLES = 'face=blur;plate=show'
DIGEST, STAMP = 'd' * 64, 's' * 64
TICK, AAC = 512, 1024
SPS, PPS = b'\x67\x4d\x00\x28', b'\x68\xee\x3c\x80'
FACTS = StreamFacts(
    codec='h264', tag='avc1', profile='Main', level=40, pix_fmt='yuv420p', field_order='progressive',
    width=1920, height=1080, time_base=Fraction(1, 15360), has_b_frames=0, rotation=0, nvdec=True,
    config=AvcConfig(77, 40, 4, (SPS,), (PPS,)),
)  # fmt: skip
VIDEO_ROW = {
    'photo_key': PHOTO.photo_key, 'path': 'store/v', 'source_state': 'present', 'start_offset_s': 0.0,
    'container': 'mp4', 'codec': 'avc1', 'codec_string': 'avc1.4d0028', 'audio_codec': 'mp4a.40.2',
    'bit_depth': 8, 'transfer': 'sdr', 'width': 1920, 'height': 1080, 'rotation_deg': 0, 'frame_rate': 30.0,
    'size_bytes': 10, 'duration_s': 10.0,
}  # fmt: skip
FACE = TrackSamples(
    'face', 'face_track:1', (Sample(4.0, (0.4, 0.4, 0.5, 0.5)), Sample(4.5, (0.45, 0.4, 0.55, 0.5)))
)
BURNED = range(60, 180)
"""The GOPs the face's frames fall in (3.0 s to 5.5 s with the held ends and the pad)."""


def _video(*, burned: bool, frames: int = 300) -> tuple[Packet, ...]:
    return tuple(
        Packet(
            pts=i * TICK, dts=i * TICK, duration=TICK, key=i % 60 == 0, idr=i % 60 == 0,
            hash=f'new{i}' if burned and i in BURNED else f'src{i}',
            units=(f'u{i}',) if i % 60 == 0 and not (burned and i in BURNED) else (),
        )
        for i in range(frames)
    )  # fmt: skip


AUDIO = tuple(
    Packet(pts=i * AAC, dts=i * AAC, duration=AAC, key=True, hash=f'a{i}') for i in range(469)
)
SOURCE = Probe(FACTS, _video(burned=False), AUDIO, Fraction(1, 48000), 0.0)
JOINED = Probe(FACTS, _video(burned=True), AUDIO, Fraction(1, 48000), 0.0)


def _row(**changes: Any) -> CopyRow:
    row = CopyRow(
        3, uuid.UUID(int=3), PHOTO.photo_key, 'video', 2, STYLES, DIGEST, BURN_RECIPE, 'pending',
        None, None, None, dt.datetime.now(dt.UTC), STAMP, None,
    )  # fmt: skip
    return dataclasses.replace(row, **changes)


class Store:
    """A folder store: a key is a path under ``root``."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.commits: list[tuple[str, str, bytes]] = []

    def _path(self, key: str) -> Path:
        path = self.root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def reserve_path(self, key: str) -> Path:
        return self._path(key)

    def commit(self, part_key: str, final_key: str) -> None:
        data = self._path(part_key).read_bytes()
        self._path(part_key).replace(self._path(final_key))
        self.commits.append((part_key, final_key, data))

    def local_path_for(self, key: str, *, write: bool = False) -> Path:
        del write
        return self.root / key

    def exists(self, key: str) -> bool:
        return (self.root / key).is_file()

    def remote(self, _root: str) -> bool:
        return False

    def fetch(self, key: str, dest_file: Path) -> None:
        raise AssertionError('a folder store hands out paths')

    def write_atomic(self, key: str, data: bytes) -> None:
        self._path(key).write_bytes(data)

    def stat(self, key: str) -> Any:
        return SimpleNamespace(size=(self.root / key).stat().st_size)

    def delete_prefix(self, prefix: str) -> int:
        target = self.root / prefix
        if target.is_dir():
            shutil.rmtree(target)
        elif target.is_file():
            target.unlink()
        return 0


class Engine:
    def __init__(self, src: Path) -> None:
        self.src = src
        self.calls: list[str] = []
        self.output = JOINED
        self.fail: dict[str, BurnRunError] = {}

    def _step(self, name: str) -> None:
        self.calls.append(name)
        if name in self.fail:
            raise self.fail[name]

    def probe(self, path: Path, _video: Any) -> Probe:
        self._step('probe')
        return SOURCE if path == self.src else self.output

    def split(self, _src: Path, _video: Any, cut_times: Any, folder: Path) -> list[Path]:
        self._step('split')
        parts = [folder / f'part_{n:05d}.mp4' for n in range(len(cut_times) + 1)]
        for n, part in enumerate(parts):
            part.write_bytes(f'copy{n}'.encode())
        return parts

    def burn(self, _src: Path, _video: Any, _stream: Any, *, start_s: float, boxes: Any, times: Any,
             folder: Path, name: str) -> Path:  # fmt: skip
        self._step('burn')
        assert boxes
        assert len(times) == len(BURNED)
        assert start_s == pytest.approx(2.0)
        out = folder / f'{name}.mp4'
        out.write_bytes(b'burned ' + name.encode())
        return out

    def join(self, parts: Any, _src: Path, _video: Any, _stream: Any, folder: Path) -> Path:
        self._step('join')
        out = folder / 'joined.mp4'
        out.write_bytes(b'|'.join(p.read_bytes() for p in parts))
        return out

    def full(
        self, _src: Path, _video: Any, _stream: Any, *, boxes: Any, times: Any, folder: Path
    ) -> Path:
        self._step('full')
        out = folder / 'full.mp4'
        out.write_bytes(b'full')
        return out

    def copy(self, _src: Path, _video: Any, folder: Path) -> Path:
        self._step('copy')
        out = folder / 'copy.mp4'
        out.write_bytes(b'copy')
        return out


class World:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        self.row = _row()
        self.key: outbound.VideoKey | None = outbound.VideoKey(DIGEST, STAMP, (FACE,), 0.5)
        self.nvenc = True
        self.ended: list[tuple[str, dict[str, Any]]] = []
        self.deleted: list[int] = []
        self.checkpoints: list[dict[str, Any]] = []
        self.resume: dict[str, Any] | None = None
        self.store = Store(tmp_path / 'store')
        src = tmp_path / 'source.mp4'
        src.write_bytes(b'source')
        self.engine = Engine(src)
        scratch = tmp_path / 'scratch'
        monkeypatch.setattr(job, 'copies', SimpleNamespace(
            read_copies=self._read, mark_ready=self._ready, mark_failed=self._failed, delete_copies=self._delete,
        ))  # fmt: skip
        monkeypatch.setattr(job.photo_reads, 'photo_sources_by_key', self._sources)
        monkeypatch.setattr(job.library_video_reads, 'video_by_image_id', self._video)
        monkeypatch.setattr(job, 'video_key', self._video_key)
        monkeypatch.setattr(job, 'capabilities', self._capabilities)

        @contextlib.asynccontextmanager
        async def source_file(_store: Any, _path: str, _state: str) -> Any:
            yield src

        @contextlib.asynccontextmanager
        async def scratch_folder(_kind: str) -> Any:
            folder = scratch / uuid.uuid4().hex
            folder.mkdir(parents=True)
            yield folder

        monkeypatch.setattr(job, 'source_file', source_file)
        monkeypatch.setattr(job, 'scratch_folder', scratch_folder)

    async def _read(self, _s: Any, _p: Any, keys: Any) -> list[CopyRow]:
        return [self.row] if self.row.copy_key in keys else []

    async def _sources(self, _s: Any, _p: Any, _keys: Any) -> dict[int, PhotoSource]:
        return {PHOTO.photo_key: PHOTO}

    async def _video(self, _s: Any, _p: Any, _image: Any) -> dict[str, Any]:
        return dict(VIDEO_ROW)

    def change_key(self, **changes: Any) -> None:
        assert self.key is not None
        self.key = dataclasses.replace(self.key, **changes)

    async def _video_key(self, _s: Any, _p: Any, _photo: Any, styles: str) -> Any:
        assert styles == STYLES
        return self.key

    async def _capabilities(self, _ctx: Any) -> tuple[bool, bool]:
        return self.nvenc, True

    async def _ready(self, _s: Any, _p: Any, copy_key: int, **kw: Any) -> bool:
        assert copy_key == self.row.copy_key
        self.ended.append(('ready', kw))
        return True

    async def _failed(self, _s: Any, _p: Any, copy_key: int, reason: str) -> bool:
        assert copy_key == self.row.copy_key
        self.ended.append(('failed', {'reason': reason}))
        return True

    async def _delete(self, _s: Any, _p: Any, keys: Any) -> int:
        self.deleted.extend(keys)
        return len(keys)

    def ctx(self) -> Any:
        @contextlib.asynccontextmanager
        async def session() -> Any:
            yield None

        async def checkpoint(cursor: dict[str, Any]) -> None:
            self.checkpoints.append(dict(cursor))

        return SimpleNamespace(
            params={'copy_keys': [self.row.copy_key], 'image_id': IMAGE},
            cancelled=lambda: False,
            session=session,
            checkpoint=checkpoint,
            resume_from=self.resume,
            job_id=uuid.uuid4(),
        )

    async def run(self) -> dict[str, Any]:
        return await job.execute(
            self.ctx(),
            project=PROJECT,
            project_key=5,
            store=self.store,
            make_engine=lambda _nvdec: self.engine,
        )

    def final(self) -> Path:
        return self.store.root / outbound_keys.video_key(5, IMAGE, self.row.copy_id)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> World:
    return World(monkeypatch, tmp_path)


async def test_the_segment_path_commits_the_joined_file(world: World) -> None:
    result = await world.run()
    assert world.engine.calls == ['probe', 'split', 'burn', 'join', 'probe']
    assert world.final().read_bytes() == b'copy0|burned 60-180|copy2'
    assert world.ended == [('ready', {'method': 'segments', 'fallback': None, 'size': 25})]
    assert result['method'] == 'segments'
    assert result['encoder'] == 'hardware'
    assert set(result['timings_s']) >= {'probe', 'split', 'burn', 'join', 'check', 'commit'}
    parts = world.store.root / outbound_keys.parts_folder(5, IMAGE, world.row.copy_id)
    assert not parts.exists()
    assert [c[1] for c in world.store.commits].count(
        outbound_keys.video_key(5, IMAGE, world.row.copy_id)
    ) == 1


async def test_a_failed_check_falls_back_to_the_full_path(world: World) -> None:
    world.engine.output = dataclasses.replace(JOINED, video=JOINED.video[:-1])
    await world.run()
    assert world.engine.calls[-1] == 'full'
    assert world.final().read_bytes() == b'full'
    assert world.ended == [
        ('ready', {'method': 'full', 'fallback': 'join_check_failed', 'size': 4})
    ]


async def test_nothing_is_committed_before_the_check(world: World) -> None:
    world.engine.output = dataclasses.replace(JOINED, video=JOINED.video[:-1])
    world.engine.fail['full'] = BurnRunError('unsupported_input')
    await world.run()
    final = outbound_keys.video_key(5, IMAGE, world.row.copy_id)
    assert all(commit[1] != final for commit in world.store.commits)
    assert not world.final().exists()
    assert world.ended == [('failed', {'reason': 'unsupported_input'})]


@pytest.mark.parametrize('field', ['digest', 'stamp'])
async def test_a_moved_box_revision_or_ledger_stamp_supersedes_the_copy(
    world: World, field: str
) -> None:
    if field == 'digest':
        world.change_key(digest='e' * 64)
    else:
        world.change_key(stamp='e' * 64)
    result = await world.run()
    assert world.deleted == [world.row.copy_key]
    assert world.engine.calls == []
    assert world.ended == []
    assert result == {'superseded': 1}


async def test_an_unsettled_analysis_supersedes_the_copy(world: World) -> None:
    world.key = None
    assert await world.run() == {'superseded': 1}
    assert world.deleted == [world.row.copy_key]


async def test_a_redelivered_job_reuses_its_checkpointed_parts(world: World) -> None:
    await world.run()
    staged = world.checkpoints[-1]['parts']
    assert list(staged) == ['60-180.mp4']
    data = b'burned 60-180'
    assert staged['60-180.mp4'] == hashlib.sha256(data).hexdigest()
    again = World.__new__(World)
    again.__dict__.update(world.__dict__)
    again.ended, again.checkpoints = [], []
    again.engine.calls = []
    again.resume = {'parts': staged}
    key = outbound_keys.part_key(5, IMAGE, world.row.copy_id, '60-180.mp4')
    world.store.reserve_path(key).write_bytes(data)
    await again.run()
    assert 'burn' not in again.engine.calls
    assert again.final().read_bytes() == b'copy0|burned 60-180|copy2'


async def test_a_staged_part_whose_hash_differs_is_made_again(world: World) -> None:
    world.resume = {'parts': {'60-180.mp4': '0' * 64}}
    key = outbound_keys.part_key(5, IMAGE, world.row.copy_id, '60-180.mp4')
    world.store.reserve_path(key).write_bytes(b'tampered')
    await world.run()
    assert 'burn' in world.engine.calls


async def test_a_worker_without_nvenc_fails_the_copy(world: World) -> None:
    world.nvenc = False
    await world.run()
    assert world.engine.calls == []
    assert world.ended == [('failed', {'reason': 'encoder_unavailable'})]


async def test_an_encoder_that_will_not_open_fails_the_copy(world: World) -> None:
    world.engine.fail['burn'] = BurnRunError('encoder_unavailable')
    await world.run()
    assert world.ended == [('failed', {'reason': 'encoder_unavailable'})]
    assert not world.final().exists()


async def test_a_video_with_nothing_to_cover_is_copied(world: World) -> None:
    world.change_key(tracks=())
    await world.run()
    assert world.engine.calls == ['probe', 'copy']
    assert world.ended == [('ready', {'method': 'copy', 'fallback': None, 'size': 4})]


async def test_a_copy_that_is_no_longer_pending_is_left_alone(world: World) -> None:
    world.row = _row(state='ready')
    assert await world.run() == {'skipped': 'the copy is not pending'}
    assert world.engine.calls == []
