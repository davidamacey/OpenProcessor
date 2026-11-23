"""``op.periodic.library_source_scan``: start the scan for moved and deleted files of a library.

Each library project that has a folder source gets job ``library_source_scan``; the job does the work
and a library with a scan in flight answers ``job_busy`` and waits for the next tick. The idempotency
key carries the tick's slot, so a message delivered twice starts one job.
"""

from __future__ import annotations

import time

from src.config.advisory_locks import LIBRARY_SOURCE_SCAN
from src.services.curation.bulk_ingest.sources import list_sources
from src.services.periodic.runner import (
    TickProject,
    TickReport,
    for_each_project,
    start_job_or_busy,
)


KIND = 'library_source_scan'
SLOT_S = 3600
TASK = 'op.periodic.library_source_scan'


async def scan_one(project: TickProject, slot: int) -> bool:
    """Start the scan of one library (bound by the caller); ``True`` when a job was started."""
    if project.record.kind != 'library':
        return False
    if not any(s.backend == 'folder' for s in await list_sources()):
        return False
    return await start_job_or_busy(project.id, KIND, f'{KIND}:{project.slug}:{slot}')


async def tick(now: float | None = None) -> TickReport:
    slot = int((time.time() if now is None else now) // SLOT_S)

    async def one(project: TickProject) -> None:
        await scan_one(project, slot)

    return await for_each_project(LIBRARY_SOURCE_SCAN, one, task=TASK)
