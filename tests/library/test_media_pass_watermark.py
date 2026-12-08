"""The media pass moves a folder's watermark only after a pass that really saw the folder.

The watermark (``library_media_watermark`` of the source's queue) hides every file older than it from
the next pass. A pass that could not read the folder, or could not key its path, saw nothing; if it
moved the mark anyway, every video and GPX file already in the folder stayed hidden for good (the
install of 24 November: the library scan of the video folders ended with no video, ever).
"""

from __future__ import annotations

import os
import uuid
from typing import TYPE_CHECKING, Any, cast

import pytest

from src.clients.photo_path_keys import UnservablePathError
from src.services.curation.bulk_ingest.sources import IngestSource
from src.services.library.metadata import scan
from src.services.library.metadata.scan import ScanCounts, _scan_source, _State


if TYPE_CHECKING:
    from pathlib import Path

WATERMARK = 'library_media_watermark'


class _Queue:
    def __init__(self) -> None:
        self.meta: dict[str, Any] = {}

    def meta_get(self, name: str, default: Any = None) -> Any:
        return self.meta.get(name, default)

    def meta_set(self, name: str, value: Any) -> None:
        self.meta[name] = value


class _Ctx:
    def cancelled(self) -> bool:
        return False

    def paused(self) -> bool:
        return False

    def slice_due(self) -> bool:
        return False

    async def checkpoint(self, state: dict[str, Any]) -> None:
        return None

    async def progress(self, *args: Any) -> None:
        return None


class _Run:
    """One media pass of a folder source with the reads faked: the paths the pass handed on."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
        self.queue = _Queue()
        self.seen: list[str] = []
        self.state = _State()
        self.stored: set[str] = (
            set()
        )  # the files whose rows a read stored, as the database would hold
        self.lookups = 0
        self.source = IngestSource(name='videos', backend='folder', path=str(root))
        monkeypatch.setattr(scan, 'source_queue', lambda _source: self.queue)

        async def chunk(*args: Any) -> ScanCounts:
            entries = args[-1]
            self.seen += [e.path.name for e in entries]
            self.stored |= {e.path.name for e in entries if e.kind == 'video'}
            tracks = sum(e.kind == 'track' for e in entries)
            return ScanCounts(videos=len(entries) - tracks, gpx_files=tracks)

        async def recorded(_ctx: Any, _project: Any, keyed: dict[Any, str]) -> set[Any]:
            self.lookups += 1
            return {e for e in keyed if e.path.name in self.stored}

        monkeypatch.setattr(scan, 'scan_chunk', chunk)
        monkeypatch.setattr(scan, '_recorded', recorded, raising=False)

    async def go(self) -> None:
        await _scan_source(
            cast('Any', _Ctx()),
            self.state,
            cast('Any', None),
            uuid.uuid4(),
            7,
            'store',
            self.source,
        )


def _clip(folder: Path, name: str = 'clip.mp4') -> None:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(b'x')
    os.utime(path, (1_000_000.0, 1_000_000.0))


def _keyed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scan, 'file_key', lambda path: f'source/media/{path.removeprefix("/")}')


def _unkeyed(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(path: str) -> str:
        raise UnservablePathError(f'{path!r} is not under a configured photo root')

    monkeypatch.setattr(scan, 'file_key', refuse)


@pytest.mark.asyncio
async def test_a_folder_of_videos_is_listed_and_the_mark_moves(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _keyed(monkeypatch)
    _clip(tmp_path / 'trip')
    run = _Run(monkeypatch, tmp_path / 'trip')

    await run.go()

    assert run.seen == ['clip.mp4']
    assert WATERMARK in run.queue.meta


@pytest.mark.asyncio
async def test_a_folder_the_pass_cannot_key_fails_by_name_and_leaves_the_mark(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _unkeyed(monkeypatch)
    _clip(tmp_path / 'trip')
    run = _Run(monkeypatch, tmp_path / 'trip')

    with pytest.raises(UnservablePathError, match='not under a configured photo root'):
        await run.go()

    assert WATERMARK not in run.queue.meta


@pytest.mark.asyncio
async def test_the_pass_after_a_mount_repair_lists_the_clips_an_earlier_pass_could_not_see(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _keyed(monkeypatch)
    root = tmp_path / 'trip'
    run = _Run(monkeypatch, root)

    await run.go()  # the folder is not mounted yet: the walk cannot list it

    assert WATERMARK not in run.queue.meta
    assert run.state.counts.failed == 1, 'an unreadable folder is a failure the job reports'

    _clip(root)  # mounted; the clip is older than the first pass
    await run.go()

    assert run.seen == ['clip.mp4']
    assert WATERMARK in run.queue.meta


@pytest.mark.asyncio
async def test_a_clip_copied_in_with_its_old_time_is_found_by_the_next_pass(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _keyed(monkeypatch)
    root = tmp_path / 'trip'
    _clip(root, 'january.mp4')
    run = _Run(monkeypatch, root)
    await run.go()
    assert run.seen == ['january.mp4']

    _clip(root, 'camera_card.mp4')  # cp -p: the camera's time, older than the first pass
    await run.go()

    assert run.seen == ['january.mp4', 'camera_card.mp4']


@pytest.mark.asyncio
async def test_a_file_the_database_holds_is_not_read_again_however_old_it_is(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _keyed(monkeypatch)
    root = tmp_path / 'trip'
    _clip(root, 'january.mp4')
    run = _Run(monkeypatch, root)
    await run.go()

    await run.go()
    await run.go()

    assert run.seen == ['january.mp4']
    assert run.state.counts.unchanged == 2
    assert run.lookups == 2, 'one lookup for a page of listed files, not one per file'


@pytest.mark.asyncio
async def test_a_gpx_file_is_read_once_and_again_when_its_size_changes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _keyed(monkeypatch)
    root = tmp_path / 'trip'
    _clip(root, 'day1.gpx')
    run = _Run(monkeypatch, root)
    await run.go()
    await run.go()
    assert run.seen == ['day1.gpx']

    (root / 'day1.gpx').write_bytes(b'longer')
    os.utime(root / 'day1.gpx', (1_000_000.0, 1_000_000.0))  # rewritten, the old time kept
    await run.go()

    assert run.seen == ['day1.gpx', 'day1.gpx']


@pytest.mark.asyncio
async def test_a_gpx_file_that_vanished_while_read_is_tried_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _keyed(monkeypatch)
    root = tmp_path / 'trip'
    _clip(root, 'day1.gpx')
    run = _Run(monkeypatch, root)

    async def outage(*args: Any) -> ScanCounts:
        run.seen += [e.path.name for e in args[-1]]
        return ScanCounts(missing=1)  # the mark moves past a missing file; the ledger must not

    monkeypatch.setattr(scan, 'scan_chunk', outage)
    await run.go()
    assert WATERMARK in run.queue.meta
    await run.go()

    assert run.seen == ['day1.gpx', 'day1.gpx']
