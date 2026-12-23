"""A dataset import says how far it is after every photo, not only when a chunk ends.

A chunk is many photos at most of a second each, so a bar that moved per chunk stood at zero for minutes.
The job's own ``progress`` writes at most once per ``PROGRESS_MIN_INTERVAL_S``, so a call per photo is not a
database write per photo.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from src.core.exceptions import EngineUnavailableError
from src.services.curation.dataset_import import chunk, runner
from src.services.curation.dataset_import.report import ImportReport


class Ledger:
    def __init__(self, n: int) -> None:
        self.pending = [SimpleNamespace(key=f'k{i}', prior=None, order=i) for i in range(n)]

    async def seed(self, _entries: Any) -> None:
        return None

    async def finished_report(self) -> tuple[ImportReport, int]:
        return ImportReport(images_created=5), 5

    async def claim(self, limit: int, *, after: int) -> list[Any]:
        return [c for c in self.pending if c.order > after][:limit]

    async def save_report(self, _report: Any, *, issues: list[dict[str, Any]]) -> None:
        return None


class Job:
    def __init__(self) -> None:
        self.seen: list[tuple[int, int, int, int]] = []
        self.forced = 0

    def cancelled(self) -> bool:
        return False

    async def progress(
        self, done: int, total: Any = None, stage: Any = None, counters: Any = None, *, force=False
    ) -> None:
        self.forced += force
        self.seen.append(
            (done, counters['images_done'], counters['images_failed'], counters['chunks_done'])
        )


def _entry(key: str, content: str = '') -> Any:
    return SimpleNamespace(rel_path=key, source_stem=key, content=content or key)


async def _load(_ctx: Any, entry: Any) -> tuple[Any, str]:
    return SimpleNamespace(content=SimpleNamespace(sha256=entry.content)), entry.rel_path


def _chunk_ctx() -> Any:
    return SimpleNamespace(
        enqueue_pending=None, source_format='yolo', added_to_existing=set(), stem_resolutions={}
    )


@pytest.mark.asyncio
async def test_the_bar_moves_with_every_photo_of_a_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    async def import_one(_ctx: Any, entry: Any, _photo: Any, _prior: Any) -> ImportReport:
        if entry.rel_path == 'k1':
            return ImportReport(images_failed=1)
        return ImportReport(images_created=1)

    monkeypatch.setenv('OP_DATASET_IMPORT_CHUNK', '5')
    monkeypatch.setattr(chunk, '_import_one', import_one)
    monkeypatch.setattr(chunk, 'load_photo', _load)
    ctx: Any = SimpleNamespace(
        ledger=Ledger(3),
        uses_detector=False,
        profile=None,
        after_chunk=None,
        enqueue_pending=None,
        source_format='yolo',
        added_to_existing=set(),
        stem_resolutions={},
    )
    job = Job()
    entries: Any = [_entry(f'k{i}') for i in range(3)]
    outcome = await runner.run_import_job(job, ctx, entries)
    assert job.seen == [
        (5, 5, 0, 1),
        (6, 6, 0, 1),
        (7, 6, 1, 1),
        (8, 7, 1, 1),
        (8, 7, 1, 2),
    ]
    assert job.forced == 1  # the first; the others leave the pace to the job context
    assert (outcome.report.images_created, outcome.report.images_failed) == (7, 1)


@pytest.mark.asyncio
async def test_the_images_of_a_chunk_are_imported_at_the_same_time_but_one_content_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One at a time an import ran at the round trip of a photo, 0.7 s, where a folder ingest does 15 a second."""
    order: list[str] = []
    both = asyncio.Barrier(2)

    async def import_one(_ctx: Any, entry: Any, _photo: Any, _prior: Any) -> ImportReport:
        order.append(f'{entry.rel_path} starts')
        if entry.rel_path in (
            'a',
            'b',
        ):  # different photos: each waits for the other to be under way
            await asyncio.wait_for(both.wait(), 5)
        order.append(f'{entry.rel_path} ends')
        return ImportReport(images_created=1)

    monkeypatch.setattr(chunk, '_import_one', import_one)
    monkeypatch.setattr(chunk, 'load_photo', _load)
    entries: Any = [_entry('a', 'one'), _entry('a again', 'one'), _entry('b', 'two')]
    report = await chunk.import_chunk(_chunk_ctx(), entries, {})
    assert report.images_created == 3
    assert order.index('a ends') < order.index('a again starts')


@pytest.mark.asyncio
async def test_a_refusal_lets_the_images_under_way_end_and_a_second_run_leaves_them_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ran: list[str] = []
    loading = True

    async def import_one(_ctx: Any, entry: Any, _photo: Any, _prior: Any) -> ImportReport:
        ran.append(entry.rel_path)
        if entry.rel_path == 'b' and loading:
            raise EngineUnavailableError('the image engine is not ready; retry later')
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        return ImportReport(images_created=1)

    monkeypatch.setattr(chunk, '_import_one', import_one)
    monkeypatch.setattr(chunk, 'load_photo', _load)
    entries: Any = [_entry('a'), _entry('b')]
    done: dict[str, ImportReport] = {}
    with pytest.raises(EngineUnavailableError):
        await chunk.import_chunk(_chunk_ctx(), entries, {}, done=done)
    assert list(done) == ['a']
    loading = False
    report = await chunk.import_chunk(_chunk_ctx(), entries, {}, done=done)
    assert ran == ['a', 'b', 'b']
    assert report.images_created == 2
