"""The first statistics snapshot and the first health check of a library, started once it holds photos.

The nightly jobs (``library_statistics`` from 04:00, ``library_health`` from 02:00 of the library's day) leave a
library that was made and filled today with "Not computed yet" and no health run until the night. A library that
holds photos and has never had a snapshot, or never finished a check, gets that job started now:

* when a library's photo run ends (:func:`start_after_run`): the idempotency key is the run's job id, so a
  redelivered run starts one job, and the run is its parent;
* on the assignment tick (:func:`start_on_tick`), for photos that came another way (an upload has no run): the key
  carries the hour, so a job that fails is asked for again once an hour, not every tick.

Each kind is asked for only while it has never produced its first result; after that the nightly jobs, the
"Compute now" and "Run now" buttons keep it current. A start refused with ``job_busy`` (a job of the kind is
live) is not an error: the live job produces the first result.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from src.db.repos import library_photo_reads, library_report, library_statistics
from src.db.session import async_session_factory, project_tx
from src.services.library import health_report, statistics as statistics_service
from src.services.periodic.runner import start_job_or_busy


if TYPE_CHECKING:
    import uuid

REQUESTER: Final = 'library-first-reports'
FIRST_CHECK_SLOTS: Final = 4
"""The tick looks at one slot in four (a minute): three small reads a library, nothing to start afterwards."""
RETRY_S: Final = 3600
"""A start from the tick is not repeated for this long, so a failing job is not retried every tick."""


def wanted(*, photos: int, has_snapshot: bool, health_ran: bool) -> list[str]:
    """The job kinds a library with ``photos`` stored photos still lacks a first result of."""
    if photos == 0:
        return []
    return [
        kind
        for kind, missing in (
            (statistics_service.JOB_KIND, not has_snapshot),
            (health_report.JOB_KIND, not health_ran),
        )
        if missing
    ]


async def read_wanted(project_id: uuid.UUID) -> list[str]:
    """Read what :func:`wanted` needs in one short transaction."""
    async with async_session_factory()() as session, project_tx(session, project_id):
        photos = await library_photo_reads.stored_photo_total(session, project_id)
        if photos == 0:
            return []
        snapshot = await library_statistics.read_snapshot(session, project_id)
        last = await library_report.newest_result(session, project_id, health_report.JOB_KIND)
    return wanted(
        photos=photos, has_snapshot=snapshot is not None, health_ran='finished_at' in (last or {})
    )


async def start_after_run(project_id: uuid.UUID, run_id: uuid.UUID) -> bool:
    """Start the first jobs after the photo run ``run_id`` of the bound library ended; ``True`` when one
    was started."""
    started = False
    for kind in await read_wanted(project_id):
        started |= await start_job_or_busy(
            project_id,
            kind,
            f'{kind}:first:run:{run_id}',
            requested_by=REQUESTER,
            parent_job_id=run_id,
        )
    return started


async def start_on_tick(project_id: uuid.UUID, slug: str, now: float) -> bool:
    """Start the first jobs of a library whose photos came without a run; ``True`` when one was started."""
    hour = int(now // RETRY_S)
    started = False
    for kind in await read_wanted(project_id):
        started |= await start_job_or_busy(
            project_id, kind, f'{kind}:first:{slug}:{hour}', requested_by=REQUESTER
        )
    return started
