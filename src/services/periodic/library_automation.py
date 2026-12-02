"""``op.periodic.library_automation``: start the rule run in every library that holds an enabled rule.

Every five minutes the tick takes ``LIBRARY_AUTOMATION_TICK`` for one library (only while it checks and starts the
job: the run itself is one at a time by the job kind's exclusive group), probes for an enabled rule and starts
``library_automation``. A library with a run in flight waits for the next tick; the idempotency key carries the time
slot, so a message delivered twice starts one job.
"""

from __future__ import annotations

import time

from src.config.advisory_locks import LIBRARY_AUTOMATION_TICK
from src.db.repos import automation_runs as repo
from src.db.session import async_session_factory, project_tx
from src.services.library.automation_run import KIND
from src.services.periodic.runner import (
    TickProject,
    TickReport,
    for_each_project,
    start_job_or_busy,
)


SLOT_S = 300
TASK = 'op.periodic.library_automation'


async def tick(now: float | None = None) -> TickReport:
    slot = int((time.time() if now is None else now) // SLOT_S)

    async def one(project: TickProject) -> None:
        if project.record.kind != 'library':
            return
        async with async_session_factory()() as session, project_tx(session, project.id):
            enabled = await repo.any_enabled(session, project.id)
        if enabled:
            await start_job_or_busy(project.id, KIND, f'{KIND}:{project.slug}:{slot}')

    return await for_each_project(LIBRARY_AUTOMATION_TICK, one, task=TASK)
