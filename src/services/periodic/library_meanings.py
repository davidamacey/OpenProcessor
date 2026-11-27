"""``op.periodic.library_meanings``: the daily meanings build, started from an hourly beat (at minute 30)
once the library's local hour has reached 1 (the library's time zone; none means UTC).

Each library project that has photos waiting on the ``meanings`` ledger, or no document yet and a model the
shipped set can be scored for, gets one ``library_meanings_build`` job a local day; a library whose model
has nothing to score with gets none (the status says off). The idempotency key carries the library's date,
so the later hourly ticks of the same day, or a message delivered twice, start nothing more, and a project
with a build in flight waits for the next night. It comes before the exclusion check and the memories
build, which read its results, in every zone.
"""

from __future__ import annotations

import datetime as dt

from src.config.advisory_locks import LIBRARY_MEANINGS_BUILD
from src.db.session import async_session_factory
from src.services.library import settings as library_settings
from src.services.library.meanings.build import JOB_KIND, wants_run
from src.services.periodic.runner import (
    TickProject,
    TickReport,
    for_each_project,
    start_job_or_busy,
)


TASK = 'op.periodic.library_meanings'
HOUR = 1
"""The local hour from which the day's build may start."""


async def tick(now: dt.datetime | None = None) -> TickReport:
    at = dt.datetime.now(dt.UTC) if now is None else now

    async def one(project: TickProject) -> None:
        if project.record.kind != 'library':
            return
        async with async_session_factory()() as session:
            moment = await library_settings.local_moment(session, project.id, at)
            if moment.hour < HOUR or not await wants_run(session, project.id):
                return
        await start_job_or_busy(
            project.id, JOB_KIND, f'library_meanings:{project.slug}:{moment.day.isoformat()}'
        )

    return await for_each_project(LIBRARY_MEANINGS_BUILD, one, task=TASK)
