"""``op.periodic.library_memories``: the nightly memories build, at 03:00 (UTC) from the beat.

Each library project whose setting ``memories_enabled`` is on gets one ``library_memories_build`` job; a
library with the setting off gets none. The idempotency key carries the date, so a message delivered twice
starts one job, and a project with a build in flight waits for the next night.
"""

from __future__ import annotations

import datetime as dt

from src.config.advisory_locks import LIBRARY_MEMORIES_NIGHTLY
from src.db.session import async_session_factory
from src.services.library.memories.job import JOB_KIND, memories_enabled
from src.services.periodic.runner import (
    TickProject,
    TickReport,
    for_each_project,
    start_job_or_busy,
)


TASK = 'op.periodic.library_memories'


async def tick(now: dt.datetime | None = None) -> TickReport:
    day = (dt.datetime.now(dt.UTC) if now is None else now).date().isoformat()

    async def one(project: TickProject) -> None:
        if project.record.kind != 'library':
            return
        async with async_session_factory()() as session:
            if not await memories_enabled(session, project.id):
                return
        await start_job_or_busy(project.id, JOB_KIND, f'library_memories:{project.slug}:{day}')

    return await for_each_project(LIBRARY_MEMORIES_NIGHTLY, one, task=TASK)
