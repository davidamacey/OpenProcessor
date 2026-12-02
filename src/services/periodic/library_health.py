"""``op.periodic.library_health``: the nightly health check, started from an hourly beat once the library's local
hour has reached 02:00 (the library's time zone; none means UTC), after the source scan has read the folders.

Each library project gets one ``library_health`` job a local day. The idempotency key carries the library's date,
so the later hourly ticks of the same day, or a message delivered twice, start nothing more, and a library with a
run in flight (the job's exclusive group) waits for the next night. The job stops itself at the library's
``health_check_minutes`` and the next night continues from ``photos.checked_at``.
"""

from __future__ import annotations

import datetime as dt

from src.config.advisory_locks import LIBRARY_HEALTH_NIGHTLY
from src.db.session import async_session_factory
from src.services.library import settings as library_settings
from src.services.library.health_report import JOB_KIND
from src.services.periodic.runner import (
    TickProject,
    TickReport,
    for_each_project,
    start_job_or_busy,
)


TASK = 'op.periodic.library_health'
HOUR = 2
"""The local hour from which the day's check may start (after the exclusion check at 2 in the same hour: the two
share no table and the check only starts a job)."""


async def start_one(project: TickProject, at: dt.datetime) -> bool:
    """Start the day's check of one library when its local hour has come; ``False`` for a workspace project, an
    hour before 02:00, or a day that already has its job."""
    if project.record.kind != 'library':
        return False
    async with async_session_factory()() as session:
        moment = await library_settings.local_moment(session, project.id, at)
    if moment.hour < HOUR:
        return False
    return await start_job_or_busy(
        project.id, JOB_KIND, f'{JOB_KIND}:{project.slug}:{moment.day.isoformat()}'
    )


async def tick(now: dt.datetime | None = None) -> TickReport:
    at = dt.datetime.now(dt.UTC) if now is None else now

    async def one(project: TickProject) -> None:
        await start_one(project, at)

    return await for_each_project(LIBRARY_HEALTH_NIGHTLY, one, task=TASK)
