"""``op.periodic.class_rename_repair``: finish the repair of class renames made before former names
were recorded (``docs/design/class_rename_resolution_plan.md``, section 5).

``db-migrate`` reads the stored labels once. This tick reads what that run had no time for, reads
them once more :data:`READ_AGAIN_AFTER_S` after the first reading ended (a process of the previous
version may have renamed a class while the upgrade went on), and queues ``fold_rebuild`` for each
project holding a repaired name no rebuild has read. Only a rebuild of this version marks a name
read, so one that a process of the previous version ran is queued again, in a later hour. Once every
name is marked, a tick reads the mark and an empty index and starts nothing.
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
READ_AGAIN_AFTER_S = 3600.0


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
    """Read what is due, then the projects whose repaired names wait for a rebuild."""
    report, done = rename_repair.scan(every_project, budget_s=BUDGET_S, settle_s=READ_AGAIN_AFTER_S)
    if report.batches:
        rename_repair.log_report(report, done)
    with every_project() as conn:
        return set(repo.unrebuilt_projects(conn))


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
            # one start an hour at most; a live rebuild of the project answers ``job_busy``
            await start_job_or_busy(project.id, KIND, f'class_rename:{at:%Y%m%d%H}')

    return await for_each_project(CLASS_RENAME_REPAIR, one, task=TASK)
