"""A Live Photo's clip that was stored as a video is paired and leaves the videos, whichever scan path finds it.

On the owner's library 2,251 clips sat in the timeline as videos beside the stills they belong to: the scan that
pairs them (the media pass, then the relink) never reached its relink, because a later source or chunk failed the
job. Two things keep that from hiding the repair again: a stored clip that a re-read now pairs is removed as a
video at once, and each source's clips are paired when its own media pass ends, before the next source is read.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.db.repos.library_videos import KnownVideo
from src.domain.capture_metadata import CaptureMetadata
from src.domain.gps_track import AudioStreamFacts, FileTracks, StreamFacts, VideoStreamFacts
from src.services.library.metadata import scan
from src.services.library.metadata.bundles import Linked
from src.services.library.metadata.scan import MediaEntry, ScanCounts, VideoRead
from tests._fake_args import fake_job_context, fake_photo_path_client


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

PHOTO_OF_CLIP = 41
JOB = uuid.uuid4()


def _read() -> VideoRead:
    streams = StreamFacts(
        duration_s=1.5,
        width=1440,
        height=1080,
        frame_rate=30.0,
        rotation_deg=0,
        container='mov',
        start_offset_s=None,
        video=VideoStreamFacts('hvc1', 'hvc1.2.4.L120.B0', 8, 'sdr'),
        audio=AudioStreamFacts('mp4a', 'mp4a.40.2'),
    )
    capture = CaptureMetadata(
        exif_status='ok',
        taken_local='2023-10-10T14:00:01',
        offset_source='none',
        time_source='container',
    )
    return VideoRead(capture, FileTracks(False, None, None, streams, ()))


@asynccontextmanager
async def _session() -> AsyncIterator[object]:
    yield object()


class _World:
    """What the scan reads and writes around a pass over one clip file, kept in memory."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, known: dict[str, KnownVideo]) -> None:
        self.removed: list[tuple[uuid.UUID, tuple[int, ...]]] = []
        self.stored: list[Any] = []
        self.known = known
        self.monkeypatch = monkeypatch
        monkeypatch.setattr(scan, 'known_videos', self._known)
        monkeypatch.setattr(scan, 'erased_new_files', self._none)
        monkeypatch.setattr(scan, 'read_videos', self._reads)
        monkeypatch.setattr(scan, 'remove_registered_clips', self._remove)
        monkeypatch.setattr(scan, '_fingerprints', self._prints)
        monkeypatch.setattr(scan, '_store_videos', self._store)

    async def _known(self, *_a: Any) -> dict[str, KnownVideo]:
        return self.known

    async def _none(self, *_a: Any) -> set[str]:
        return set()

    async def _reads(self, _client: Any, items: Any) -> list[VideoRead]:
        return [_read() for _ in items]

    async def _remove(self, job: uuid.UUID, _project: uuid.UUID, photo_keys: Any) -> int:
        self.removed.append((job, tuple(photo_keys)))
        return len(photo_keys)

    async def _prints(self, *_a: Any) -> dict[str, Any]:
        return {}

    async def _store(
        self, _s: Any, _p: Any, _k: Any, _pol: Any, _src: Any, changed: Any, *_a: Any
    ) -> None:
        self.stored += [key for (_entry, key, _read), _known in changed]

    async def scan(self, tmp_path: Path, key: str, *, linked: bool) -> None:
        async def link(_s: Any, _p: Any, _k: int, members: Any) -> Linked:
            return Linked(linked={m.storage_key: 7 for m in members} if linked else {})

        self.monkeypatch.setattr(scan, 'link_members', link)
        file = tmp_path / 'IMG_1.MOV'
        file.write_bytes(b'x' * 900)
        entry = MediaEntry(file, 900, file.stat().st_mtime_ns)
        await scan._scan_videos(
            fake_job_context(SimpleNamespace(session=_session, job_id=JOB)),
            fake_photo_path_client(object()),
            uuid.uuid4(),
            1,
            'store',
            'media_scan',
            {entry: key},
            ScanCounts(),
        )


def _stored_video() -> dict[str, KnownVideo]:
    return {
        'source/trip/IMG_1.MOV': KnownVideo(
            video_key=3,
            photo_key=PHOTO_OF_CLIP,
            size_bytes=900,
            scanned_at=datetime(2026, 12, 4, tzinfo=UTC),
            tracks_reader='tracks@old',
        )
    }


@pytest.mark.asyncio
async def test_a_stored_video_that_a_re_read_pairs_with_a_still_is_removed_as_a_video(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    world = _World(monkeypatch, known=_stored_video())
    await world.scan(tmp_path, 'source/trip/IMG_1.MOV', linked=True)

    assert world.removed == [(JOB, (PHOTO_OF_CLIP,))]
    assert world.stored == [], 'a paired clip is not stored as a video again'


@pytest.mark.asyncio
async def test_a_stored_video_with_no_still_stays_a_video(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    world = _World(monkeypatch, known=_stored_video())

    await world.scan(tmp_path, 'source/trip/IMG_1.MOV', linked=False)

    assert world.removed == []
    assert world.stored == ['source/trip/IMG_1.MOV']


@pytest.mark.asyncio
async def test_a_new_clip_that_pairs_has_no_video_to_remove(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    world = _World(monkeypatch, known={})

    await world.scan(tmp_path, 'source/trip/IMG_1.MOV', linked=True)

    assert world.removed == []


class _Source:
    def __init__(self, name: str) -> None:
        self.name = name
        self.backend = 'folder'


@pytest.mark.asyncio
async def test_each_sources_clips_are_paired_before_the_next_source_is_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []
    sources = [_Source('first'), _Source('second')]

    @asynccontextmanager
    async def bound(_ctx: Any) -> AsyncIterator[uuid.UUID]:
        yield uuid.uuid4()

    async def policy() -> str:
        return 'store'

    async def listed() -> list[_Source]:
        return sources

    async def scan_source(*args: Any) -> None:
        name = args[-1].name
        order.append(f'media:{name}')
        if name == 'second':
            msg = 'the second source fails the job'
            raise RuntimeError(msg)

    async def relink_photos(*args: Any) -> None:
        order.append(f'relink:{args[-2].name}')

    async def relink_orphans(*_a: Any) -> None:
        order.append('orphans')

    monkeypatch.setattr(scan, 'bound_job_project', bound)
    monkeypatch.setattr(scan, 'get_location_policy', policy)
    monkeypatch.setattr(scan, 'get_photo_path_client', lambda: object())
    monkeypatch.setattr(scan, 'current_project_key', lambda: 7)
    monkeypatch.setattr(scan, 'list_sources', listed)
    monkeypatch.setattr(scan, '_scan_source', scan_source)
    monkeypatch.setattr(scan, '_relink_photos', relink_photos)
    monkeypatch.setattr(scan, '_relink_orphans', relink_orphans)

    async def checkpoint(_state: Any) -> None:
        return None

    ctx = SimpleNamespace(resume_from=None, checkpoint=checkpoint)
    with pytest.raises(RuntimeError, match='second source'):
        await scan.run(fake_job_context(ctx))

    assert order == ['media:first', 'relink:first', 'media:second']
