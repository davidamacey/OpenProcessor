"""``op.periodic.share_sweep``: hourly, remove what a share leaves behind (chapter 15 INTERFACE section 9).

Under the advisory lock ``SHARE_SWEEP`` (one tick at a time on the deployment): the visitor sessions past their
``expires_at`` and those of a revoked link (S13, at most ``BATCH`` rows in a transaction of their own, repeated
while a batch is full) and, the same way, the places of uploads a dead server never finished (they stopped counting
by themselves; this removes the rows), then, for each library under its own lock, the files of the share zips older
than their 24 hours (a zip's status already answers ``expired`` past that time; the tick only frees the space).
Every step is repeatable: deleting what is gone is harmless.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from src.config.advisory_locks import SHARE_SWEEP
from src.core.logging import get_logger
from src.db.repos import share_links, share_uploads
from src.db.session import async_session_factory, deployment_tx
from src.domain.share_words import SHARE_ZIP_KEEP_HOURS
from src.services.periodic.runner import TickProject, for_each_project, tick_lock
from src.services.sharing import share_zip


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from sqlalchemy.ext.asyncio import AsyncSession

logger = get_logger(__name__)

TASK: Final = 'op.periodic.share_sweep'
BATCH: Final = 500
MAX_BATCHES: Final = 200
"""A tick stops after this many full batches of one kind; the next tick goes on."""


@dataclass
class SweepReport:
    expired_sessions: int = 0
    revoked_sessions: int = 0
    stale_reservations: int = 0
    zip_files: int = 0
    skipped_busy: bool = False


async def _drain(statement: Callable[[AsyncSession], Awaitable[int]]) -> int:
    total = 0
    for _ in range(MAX_BATCHES):
        async with async_session_factory()() as session, deployment_tx(session, 'share sweep'):
            removed = await statement(session)
        total += removed
        if removed < BATCH:
            break
    return total


async def _sessions(now: dt.datetime, report: SweepReport) -> None:
    report.expired_sessions = await _drain(
        lambda s: share_links.delete_expired_sessions(s, now, BATCH)
    )
    report.revoked_sessions = await _drain(
        lambda s: share_links.delete_revoked_link_sessions(s, BATCH)
    )


async def _reservations(report: SweepReport) -> None:
    report.stale_reservations = await _drain(
        lambda s: share_uploads.delete_stale_reservations(s, BATCH)
    )


async def tick(*, now: dt.datetime | None = None) -> SweepReport:
    moment = now or dt.datetime.now(dt.UTC)
    report = SweepReport()
    async with tick_lock(SHARE_SWEEP) as held:
        if not held:
            report.skipped_busy = True
            return report
        await _sessions(moment, report)
        await _reservations(report)

    async def zips_of(project: TickProject) -> None:
        if project.record.kind != 'library':
            return
        report.zip_files += await share_zip.delete_files(
            project.id, project.lock_key, before=moment - dt.timedelta(hours=SHARE_ZIP_KEEP_HOURS)
        )

    await for_each_project(SHARE_SWEEP, zips_of, task=TASK)
    logger.info(
        'share_swept',
        expired_sessions=report.expired_sessions,
        revoked_sessions=report.revoked_sessions,
        stale_reservations=report.stale_reservations,
        zip_files=report.zip_files,
    )
    return report
