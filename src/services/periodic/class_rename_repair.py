"""``op.periodic.class_rename_repair``: finish the repair of class renames made before former names
were recorded (``docs/design/class_rename_resolution_plan.md``, section 5).

``db-migrate`` reads the stored labels once. This tick reads what that run had no time for, reads
them once more an hour after the first reading ended
(:data:`src.services.classes.rename_repair.READ_AGAIN_AFTER_S`), and queues ``fold_rebuild`` for each
project holding a repaired name no rebuild has read. Only a rebuild of this version marks a name
read, so one that a process of the previous version ran is queued again, in a later hour.

An archived or paused project waits, as does one whose rebuild is live, and one whose rebuild failed
or was cancelled waits :data:`RETRY_AFTER_S`. With no project due, a tick reads the mark by its key
and asks once for the due projects, and does nothing else.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
from typing import TYPE_CHECKING

from sqlalchemy.orm import Session

from src.config.advisory_locks import CLASS_RENAME_REPAIR
from src.db.engine import get_sync_engine
from src.db.repos import class_rename_repair as repo
from src.db.session import sync_deployment_tx, system_actor
from src.services.classes import rename_repair
from src.services.periodic.runner import (
    TickProject,
    TickReport,
    for_each_project,
    start_job_or_busy,
    tick_lock,
)


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterator

    from sqlalchemy import Connection


KIND = 'fold_rebuild'
TASK = 'op.periodic.class_rename_repair'
BUDGET_S = 30.0
"""One tick's reading time: inside the tick's limit with a last statement at its own."""
RETRY_AFTER_S = 24 * 3600.0


@contextlib.contextmanager
def every_project() -> Iterator[Connection]:
    """One transaction over every project's rows."""
    with (
        system_actor('class rename repair'),
        Session(get_sync_engine()) as session,
        sync_deployment_tx(session, 'class rename repair'),
    ):
        yield session.connection()


def read_and_list() -> set[uuid.UUID]:
    """Read what is due, then the projects a rebuild may be started for."""
    report, done = rename_repair.scan(every_project, budget_s=BUDGET_S)
    if report.batches:
        rename_repair.log_report(report, done)
    with every_project() as conn:
        return set(repo.projects_due_rebuild(conn, kind=KIND, wait_s=RETRY_AFTER_S))


async def tick(*, now: dt.datetime | None = None) -> TickReport | None:
    at = now or dt.datetime.now(dt.UTC)
    async with tick_lock(CLASS_RENAME_REPAIR) as held:
        if not held:
            return None
        due = await asyncio.to_thread(read_and_list)
    if not due:
        return None

    async def one(project: TickProject) -> None:
        if project.id in due:
            # one start an hour at most; a rebuild that went live since answers ``job_busy``
            await start_job_or_busy(project.id, KIND, f'class_rename:{at:%Y%m%d%H}')

    return await for_each_project(CLASS_RENAME_REPAIR, one, task=TASK)
