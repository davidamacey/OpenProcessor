"""``op.periodic.library_meanings``: the daily meanings build, started from an hourly beat (at minute 30)
once the library's local hour has reached 1 (the library's time zone; none means UTC).

Each library project that has photos waiting on the ``meanings`` ledger, or no document yet and a model the
shipped set can be scored for, gets one ``library_meanings_build`` job a local day; a library whose model
has nothing to score with gets none (the status says off). The idempotency key carries the library's date,
so the later hourly ticks of the same day, or a message delivered twice, start nothing more, and a project
with a build in flight waits for the next night. It comes before the exclusion check and the memories
build, which read its results, in every zone.

``op.periodic.library_meanings_incremental`` is the safety net for every other way a photo arrives (the
direct ingest routes start no photo run, so the run-end chain never sees them): every
:data:`INCREMENTAL_SLOT_S` seconds a library with meanings on and one of its newest photos waiting on the
ledger gets one build, keyed by the library and the slot, so a message delivered twice starts one. The
job's exclusive group keeps it from stacking on a running build, and the daily tick above still covers
the photos older than the window.
"""

from __future__ import annotations

import datetime as dt

from src.config.advisory_locks import LIBRARY_MEANINGS_BUILD
from src.db.session import async_session_factory
from src.services.library import settings as library_settings
from src.services.library.meanings.build import JOB_KIND, wants_incremental_run, wants_run
from src.services.periodic.runner import (
    TickProject,
    TickReport,
    for_each_project,
    start_job_or_busy,
)


TASK = 'op.periodic.library_meanings'
INCREMENTAL_TASK = 'op.periodic.library_meanings_incremental'
INCREMENTAL_SLOT_S = 600
"""The slot of the incremental tick; the beat entry runs at the same interval."""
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


async def incremental_tick(now: dt.datetime | None = None) -> TickReport:
    at = dt.datetime.now(dt.UTC) if now is None else now
    slot = int(at.timestamp()) // INCREMENTAL_SLOT_S

    async def one(project: TickProject) -> None:
        if project.record.kind != 'library':
            return
        async with async_session_factory()() as session:
            if not await wants_incremental_run(session, project.id):
                return
        await start_job_or_busy(
            project.id, JOB_KIND, f'library_meanings:{project.slug}:slot:{slot}'
        )

    return await for_each_project(LIBRARY_MEANINGS_BUILD, one, task=INCREMENTAL_TASK)
