"""``op.periodic.plate_text_retention``: enforce a project's "keep for N days" setting for plate text.

The policy row of a project (:mod:`src.db.repos.privacy_policies`) may carry ``raw_retention_days``; with none
a reading lives as long as its photo. This hourly tick starts the ``plate_text_purge`` job with the parameter
``retention_days`` for each project that has a retention and a reading run older than it
(:func:`src.db.repos.plate_text_purge.has_run_before`, one index probe) or, in a library, a video reading or a text
alert older than it (:func:`src.db.repos.plate_text_purge.video_before`, one index probe); the job removes the readings
whose run is older (:func:`src.db.repos.plate_text_purge.items_read_before`), the video readings read before the bound
and the text alerts last touched before it, in chunks on the library queue. A person's known vehicles are never aged
out. The button that
purges at once is the same job without the parameter. At most :data:`MAX_STARTS_PER_TICK` jobs start per tick; a
workspace whose active region profile marks no plate text is skipped (its purge has no scope).

The job is the singleton of its project (the exclusive group ``region_text_write``); the idempotency key carries the
project, the setting and the day, so the later ticks of a day start nothing more (a changed setting starts one job
of its own) and a failed run is tried again the next day.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from src.config.advisory_locks import PLATE_TEXT_RETENTION
from src.db.repos import plate_text_purge as rows, privacy_policies as policies
from src.db.session import async_session_factory, project_tx
from src.services.curation.plate_text_purge import PlateTextNotMarkedError, purge_scope
from src.services.periodic.runner import (
    TickProject,
    TickReport,
    for_each_project,
    start_job_or_busy,
)


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

KIND = 'plate_text_purge'
TASK = 'op.periodic.plate_text_retention'
SLOT_S = 24 * 60 * 60
MAX_STARTS_PER_TICK = 4


async def retention_due(session: AsyncSession, project: TickProject) -> int | None:
    """The project's retention in days when it has one and a reading run older than it; else ``None``."""
    async with project_tx(session, project.id):
        policy = await policies.read_policy(session, project.id)
        days = None if policy is None else policy.raw_retention_days
        if days is None:
            return None
        old = await rows.has_run_before(session, project.id, days)
        if not old and project.record.kind == 'library':
            old = await rows.video_before(session, project.id, days)
        if not old:
            return None
        if project.record.kind != 'library':
            try:
                await purge_scope(session, project.id)
            except PlateTextNotMarkedError:
                return None
        return days


async def tick(*, now: float | None = None) -> TickReport:
    slot = int((time.time() if now is None else now) // SLOT_S)
    started = 0

    async def one(project: TickProject) -> None:
        nonlocal started
        if started >= MAX_STARTS_PER_TICK:
            return
        async with async_session_factory()() as session:
            days = await retention_due(session, project)
        if days is not None and await start_job_or_busy(
            project.id,
            KIND,
            f'{KIND}:{project.slug}:retention:{days}:{slot}',
            params={'retention_days': days},
        ):
            started += 1

    return await for_each_project(PLATE_TEXT_RETENTION, one, task=TASK)
