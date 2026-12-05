"""``op.periodic.library_source_scan``: start the scans of a library's folder sources and the motion-photo read.

Each library project that has a folder source gets job ``library_source_scan`` (moved and deleted
files) and job ``library_metadata_scan`` (videos, GPX files and members, also those added to a
folder with no new photo); the jobs do the work and a library with a scan in flight answers
``job_busy`` and waits for the next tick. The idempotency key carries the tick's slot, so a message
delivered twice starts one job of each. Every library, with a folder source or not, also gets
``library_motion_photos`` on the tick: its work list is the analysis ledger's, so photos registered before a change of
the motion analyser, or left ``failed`` by an earlier run, are read again after an upgrade with no photo run to start it.
"""

from __future__ import annotations

import time

from src.config.advisory_locks import LIBRARY_SOURCE_SCAN
from src.services.library.metadata import chain, motion_photos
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
    """Start the jobs of one library (bound by the caller); ``True`` when a job was started."""
    if project.record.kind != 'library':
        return False
    motion = await motion_photos.start_on_tick(project.id, project.slug, slot)
    if not await chain.library_has_folder_source(project.record):
        return motion
    source_scan = await start_job_or_busy(project.id, KIND, f'{KIND}:{project.slug}:{slot}')
    metadata_scan = await chain.start_on_tick(project.id, project.slug, slot)
    return motion or source_scan or metadata_scan


async def tick(now: float | None = None) -> TickReport:
    slot = int((time.time() if now is None else now) // SLOT_S)

    async def one(project: TickProject) -> None:
        await scan_one(project, slot)

    return await for_each_project(LIBRARY_SOURCE_SCAN, one, task=TASK)
