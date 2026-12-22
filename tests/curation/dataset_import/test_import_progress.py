"""A dataset import says how far it is after every photo, not only when a chunk ends.

A chunk is many photos at most of a second each, so a bar that moved per chunk stood at zero for minutes.
The job's own ``progress`` writes at most once per ``PROGRESS_MIN_INTERVAL_S``, so a call per photo is not a
database write per photo.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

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


@pytest.mark.asyncio
async def test_the_bar_moves_with_every_photo_of_a_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    async def import_one(_ctx: Any, entry: Any, _prior: Any) -> ImportReport:
        if entry.rel_path == 'k1':
            return ImportReport(images_failed=1)
        return ImportReport(images_created=1)

    monkeypatch.setenv('OP_DATASET_IMPORT_CHUNK', '5')
    monkeypatch.setattr(chunk, '_import_one', import_one)
    ctx: Any = SimpleNamespace(
        ledger=Ledger(3),
        uses_detector=False,
        profile=None,
        after_chunk=None,
        enqueue_pending=None,
        source_format='yolo',
        added_to_existing=set(),
    )
    job = Job()
    entries: Any = [SimpleNamespace(rel_path=f'k{i}') for i in range(3)]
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
