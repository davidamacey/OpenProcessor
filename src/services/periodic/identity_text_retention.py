"""``op.periodic.identity_text_retention``: enforce a project's "keep for N days" setting for plate text.

The policy row of a project (:mod:`src.db.repos.identity_text_policies`) may carry ``raw_retention_days``; with none
a reading lives as long as its photo. Once a day this tick starts the ``identity_text_purge`` job with the parameter
``retention_days`` for each project that has a retention and a reading run older than it
(:func:`src.db.repos.identity_text_purge.has_run_before`, one index probe); the job removes the readings whose run is
older (:func:`src.db.repos.identity_text_purge.items_read_before`), in chunks on the library queue. The button that
purges at once is the same job without the parameter. At most :data:`MAX_STARTS_PER_TICK` jobs start per tick; a
workspace whose active region profile marks no identity text is skipped (its purge has no scope).

The job is the singleton of its project (the exclusive group ``region_text_write``); the idempotency key carries the
project and the day, so a message delivered twice starts one job and a failed run is tried again the next day.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from src.config.advisory_locks import IDENTITY_TEXT_RETENTION
from src.db.repos import identity_text_policies as policies, identity_text_purge as rows
from src.db.session import async_session_factory, project_tx
from src.services.curation.identity_text_purge import IdentityTextNotMarkedError, purge_scope
from src.services.periodic.runner import (
    TickProject,
    TickReport,
    for_each_project,
    start_job_or_busy,
)


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

KIND = 'identity_text_purge'
TASK = 'op.periodic.identity_text_retention'
SLOT_S = 24 * 60 * 60
MAX_STARTS_PER_TICK = 4


async def retention_due(session: AsyncSession, project: TickProject) -> int | None:
    """The project's retention in days when it has one and a reading run older than it; else ``None``."""
    async with project_tx(session, project.id):
        policy = await policies.read_policy(session, project.id)
        days = None if policy is None else policy.raw_retention_days
        if days is None or not await rows.has_run_before(session, project.id, days):
            return None
        if project.record.kind != 'library':
            try:
                await purge_scope(session, project.id)
            except IdentityTextNotMarkedError:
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
            f'{KIND}:{project.slug}:retention:{slot}',
            params={'retention_days': days},
        ):
            started += 1

    return await for_each_project(IDENTITY_TEXT_RETENTION, one, task=TASK)
