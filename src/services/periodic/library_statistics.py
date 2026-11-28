"""``op.periodic.library_statistics``: the nightly statistics job, started from an hourly beat once the
library's local hour has reached 04:00 (the library's time zone; none means UTC).

Each library project gets one ``library_statistics`` job a local day. The idempotency key carries the library's
date, so the later hourly ticks of the same day, or a message delivered twice, start nothing more, and a library
with a run in flight waits for the next night.
"""

from __future__ import annotations

import datetime as dt

from src.config.advisory_locks import LIBRARY_STATISTICS_NIGHTLY
from src.db.session import async_session_factory
from src.services.library import settings as library_settings
from src.services.library.statistics import JOB_KIND
from src.services.periodic.runner import (
    TickProject,
    TickReport,
    for_each_project,
    start_job_or_busy,
)


TASK = 'op.periodic.library_statistics'
HOUR = 4
"""The local hour from which the day's job may start (after the meanings 1, the exclusion check 2, memories 3)."""


async def tick(now: dt.datetime | None = None) -> TickReport:
    at = dt.datetime.now(dt.UTC) if now is None else now

    async def one(project: TickProject) -> None:
        if project.record.kind != 'library':
            return
        async with async_session_factory()() as session:
            moment = await library_settings.local_moment(session, project.id, at)
        if moment.hour < HOUR:
            return
        await start_job_or_busy(
            project.id, JOB_KIND, f'{JOB_KIND}:{project.slug}:{moment.day.isoformat()}'
        )

    return await for_each_project(LIBRARY_STATISTICS_NIGHTLY, one, task=TASK)
