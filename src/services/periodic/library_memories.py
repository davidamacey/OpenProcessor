"""``op.periodic.library_memories``: the nightly memories build, started from an hourly beat once the
library's local hour has reached 03:00 (the library's time zone; none means UTC).

Each library project whose setting ``memories_enabled`` is on gets one ``library_memories_build`` job a
local day; a library with the setting off gets none. The idempotency key carries the library's date, so
the later hourly ticks of the same day, or a message delivered twice, start nothing more, and a project
with a build in flight waits for the next night. The meanings (local hour 1) and the exclusion check
(local hour 2) come before it in every zone.
"""

from __future__ import annotations

import datetime as dt

from src.config.advisory_locks import LIBRARY_MEMORIES_NIGHTLY
from src.db.session import async_session_factory
from src.services.library import settings as library_settings
from src.services.library.memories.job import JOB_KIND
from src.services.periodic.runner import (
    TickProject,
    TickReport,
    for_each_project,
    start_job_or_busy,
)


TASK = 'op.periodic.library_memories'
HOUR = 3
"""The local hour from which the day's build may start."""


async def tick(now: dt.datetime | None = None) -> TickReport:
    at = dt.datetime.now(dt.UTC) if now is None else now

    async def one(project: TickProject) -> None:
        if project.record.kind != 'library':
            return
        async with async_session_factory()() as session:
            moment = await library_settings.local_moment(session, project.id, at)
        if not moment.values.memories_enabled or moment.hour < HOUR:
            return
        await start_job_or_busy(
            project.id, JOB_KIND, f'library_memories:{project.slug}:{moment.day.isoformat()}'
        )

    return await for_each_project(LIBRARY_MEMORIES_NIGHTLY, one, task=TASK)
