"""Edits of source files nobody ingests (``src/services/library/source_edits.py``), offline.

The stored photos are fakes, the files are real ones under a temporary folder, the queue and the run start are
recorded: what the scan queues for a file, when it does not, and what bounds it.
"""

from __future__ import annotations

import datetime as dt
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from src.db.repos.library_files import StoredAtKey
from src.domain.photo_refresh import file_version
from src.services.curation.bulk_ingest.source_runs import BulkBusyError
from src.services.curation.bulk_ingest.sources import IngestSource
from src.services.library import source_edits
from tests._fake_args import fake_job_context


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

PROJECT = uuid.UUID(int=7)
LONG_AGO = 1_000_000_000_000_000_000
"""An mtime in 2001: older than any photo a test stores, so only a stored version can call the file edited."""
CREATED = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)


def _stored(
    photo_key: int,
    version: str | None,
    *,
    state: str = 'present',
    kind: str = 'photo',
) -> StoredAtKey:
    return StoredAtKey(photo_key, 'ab' * 16, b'\x01' * 32, version, state, kind, 4, 3, 1, CREATED)


class _Queue:
    def __init__(self, pending: int = 1) -> None:
        self.entries: list[Any] = []
        self.pending = pending
        self.known: set[tuple[str, str]] = set()

    def enqueue(self, entries: list[Any]) -> tuple[int, int]:
        fresh = [e for e in entries if (e.key, e.etag) not in self.known]
        self.known |= {(e.key, e.etag) for e in fresh}
        self.entries += fresh
        return len(fresh), len(entries) - len(fresh)

    def counts(self) -> dict[str, int]:
        return {'pending': self.pending}


class _Ctx:
    def __init__(self) -> None:
        self.stopped = False

    def cancelled(self) -> bool:
        return self.stopped

    @asynccontextmanager
    async def session(self) -> AsyncIterator[Any]:
        yield object()


class _World:
    """Files in a folder, the photos that hold them, the queue and the runs started."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.root = tmp_path
        self.photos: dict[str, list[StoredAtKey]] = {}
        self.queue = _Queue()
        self.runs: list[IngestSource] = []
        self.busy = False
        monkeypatch.setattr(source_edits, 'key_path', lambda key: tmp_path / key)
        monkeypatch.setattr(source_edits, 'source_queue', lambda _source: self.queue)
        monkeypatch.setattr(source_edits, 'stored_at_keys', self._stored_at_keys)
        monkeypatch.setattr(source_edits, 'start_source_run', self._start)
        monkeypatch.setattr(source_edits, 'async_session_factory', lambda: _Factory())

    async def _stored_at_keys(self, _session: Any, _project: Any, keys: Any) -> dict[str, Any]:
        return {k: self.photos[k] for k in keys if k in self.photos}

    async def _start(
        self, _session: Any, _project: Any, source: IngestSource, *, scan: bool
    ) -> None:
        assert scan is False, 'the files are queued: the run only drains them'
        if self.busy:
            raise BulkBusyError('run-1')
        self.runs.append(source)

    def file(self, key: str, data: bytes, mtime_ns: int) -> str:
        path = self.root / key
        path.write_bytes(data)
        os.utime(path, ns=(mtime_ns, mtime_ns))
        return file_version(mtime_ns, len(data))

    async def scan(self, keys: list[str], ctx: _Ctx | None = None) -> source_edits.EditTally:
        source = IngestSource(name='photos', backend='folder', source_id=str(uuid.uuid4()))
        return await source_edits.queue_edited_files(
            fake_job_context(ctx or _Ctx()), PROJECT, source, keys
        )


class _Factory:
    async def __aenter__(self) -> object:
        return object()

    async def __aexit__(self, *_: object) -> None:
        return None

    def __call__(self) -> _Factory:
        return self


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _World:
    return _World(tmp_path, monkeypatch)


@pytest.mark.asyncio
async def test_a_file_whose_version_is_not_the_stored_one_is_queued_and_the_run_started(
    world: _World,
) -> None:
    now = time.time_ns() - 60_000_000_000
    version = world.file('a.jpg', b'edited pixels', now)
    world.photos['a.jpg'] = [_stored(1, file_version(LONG_AGO, 99))]

    tally = await world.scan(['a.jpg'])

    assert [(e.key, e.etag, e.size) for e in world.queue.entries] == [
        (str(world.root / 'a.jpg'), version, 13)
    ]
    assert (tally.edited, tally.queued, tally.run_started) == (1, 1, True)
    assert len(world.runs) == 1


@pytest.mark.asyncio
async def test_a_file_with_the_stored_version_queues_nothing_and_starts_no_run(
    world: _World,
) -> None:
    version = world.file('a.jpg', b'same', LONG_AGO)
    world.photos['a.jpg'] = [_stored(1, version)]

    tally = await world.scan(['a.jpg'])

    assert (tally.edited, tally.queued, tally.run_started) == (0, 0, False)
    assert world.queue.entries == []
    assert world.runs == []


@pytest.mark.asyncio
async def test_no_stored_version_is_an_edit_only_when_the_file_is_newer_than_the_photo(
    world: _World,
) -> None:
    world.file('rot.jpg', b'rotted', LONG_AGO)  # bit rot keeps the old time
    world.file('edit.jpg', b'edited', int(CREATED.timestamp() * 1e9) + 10**12)
    world.photos['rot.jpg'] = [_stored(1, None)]
    world.photos['edit.jpg'] = [_stored(2, None)]

    await world.scan(['rot.jpg', 'edit.jpg'])

    assert [Path(e.key).name for e in world.queue.entries] == ['edit.jpg']


@pytest.mark.asyncio
async def test_a_file_still_being_written_waits_for_the_next_scan(world: _World) -> None:
    world.file('a.jpg', b'copying', time.time_ns())
    world.photos['a.jpg'] = [_stored(1, file_version(LONG_AGO, 1))]

    tally = await world.scan(['a.jpg'])

    assert (tally.edited, world.runs) == (0, [])


@pytest.mark.asyncio
async def test_what_the_ingest_decides_is_left_to_it(world: _World) -> None:
    for name in ('twice.jpg', 'gone.jpg', 'clip.mp4', 'nofile.jpg'):
        if name != 'nofile.jpg':
            world.file(name, b'new bytes', LONG_AGO)
        world.photos[name] = [_stored(1, file_version(5, 5))]
    world.photos['twice.jpg'].append(_stored(2, None))
    world.photos['gone.jpg'] = [_stored(3, file_version(5, 5), state='missing')]
    world.photos['clip.mp4'] = [_stored(4, file_version(5, 5), kind='video')]

    tally = await world.scan(['twice.jpg', 'gone.jpg', 'clip.mp4', 'nofile.jpg', 'unknown.jpg'])

    assert (tally.edited, world.queue.entries, world.runs) == (0, [], [])


@pytest.mark.asyncio
async def test_a_file_queued_before_is_not_queued_again_and_a_pending_row_still_starts_the_run(
    world: _World,
) -> None:
    world.file('a.jpg', b'edited', LONG_AGO)
    world.photos['a.jpg'] = [_stored(1, file_version(5, 5))]
    world.busy = True

    first = await world.scan(['a.jpg'])
    world.busy = False
    second = await world.scan(['a.jpg'])

    assert (first.queued, first.run_started) == (1, False), 'a run holds the project: the row waits'
    assert (second.queued, second.edited, second.run_started) == (0, 1, True)
    assert len(world.queue.entries) == 1


@pytest.mark.asyncio
async def test_no_pending_row_starts_no_run(world: _World) -> None:
    world.file('a.jpg', b'edited', LONG_AGO)
    world.photos['a.jpg'] = [_stored(1, file_version(5, 5))]
    world.queue.pending = 0  # the version was refused earlier: its row is failed, not pending

    tally = await world.scan(['a.jpg'])

    assert (tally.edited, tally.run_started, world.runs) == (1, False, [])


@pytest.mark.asyncio
async def test_one_scan_queues_at_most_the_bound_and_a_cancelled_scan_queues_nothing(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(source_edits, 'CHUNK', 2)
    monkeypatch.setattr(source_edits, 'EDITS_PER_TICK', 3)
    keys = [f'{n}.jpg' for n in range(8)]
    for n, key in enumerate(keys):
        world.file(key, b'x' * (n + 1), LONG_AGO)
        world.photos[key] = [_stored(n, file_version(5, 5))]

    stopped = _Ctx()
    stopped.stopped = True
    assert (await world.scan(keys, stopped)).queued == 0
    tally = await world.scan(keys)

    assert tally.queued == 4, 'chunks of 2 until 3 are queued: the check is between chunks'
    assert [Path(e.key).name for e in world.queue.entries] == keys[:4]
