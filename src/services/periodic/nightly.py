"""The shape of a nightly library tick: one job a local day for every library project, from the library's local hour.

An hourly beat calls it. Each library project (a workspace never) whose local hour has reached ``hour`` gets
one job whose idempotency key carries the library's own date, so the later hourly ticks of the same day, or a
message delivered twice, start nothing more, and a project with a job in flight waits for the next night. The
tick of one project is serialised by the advisory lock ``lock`` (``src/config/advisory_locks.py``).
"""

from __future__ import annotations

import datetime as dt

from src.db.session import async_session_factory
from src.services.library import settings as library_settings
from src.services.periodic.runner import (
    TickProject,
    TickReport,
    for_each_project,
    start_job_or_busy,
)


async def tick_nightly(
    *,
    lock: int,
    task: str,
    job_kind: str,
    key_prefix: str,
    hour: int,
    now: dt.datetime | None = None,
) -> TickReport:
    """Start ``job_kind`` once a local day in every library project, keyed ``<key_prefix>:<slug>:<date>``."""
    at = dt.datetime.now(dt.UTC) if now is None else now

    async def one(project: TickProject) -> None:
        if project.record.kind != 'library':
            return
        async with async_session_factory()() as session:
            moment = await library_settings.local_moment(session, project.id, at)
        if moment.hour < hour:
            return
        await start_job_or_busy(
            project.id, job_kind, f'{key_prefix}:{project.slug}:{moment.day.isoformat()}'
        )

    return await for_each_project(lock, one, task=task)
