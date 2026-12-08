"""``op.periodic.project_size_reconcile``: start the recount of the kept data sizes of each project.

The counters of ``project_data_sizes`` are exact as long as every write went through their triggers;
the job (``services/project_sizes``) finds and corrects what did not. A project with a recount in
flight answers ``job_busy`` and waits for the next tick; the idempotency key carries the time slot,
so a message delivered twice starts one job.
"""

from __future__ import annotations

import time

from src.config.advisory_locks import PROJECT_SIZE_RECONCILE
from src.services.periodic.runner import (
    TickProject,
    TickReport,
    for_each_project,
    start_job_or_busy,
)


KIND = 'project_size_reconcile'
SLOT_S = 6 * 3600
TASK = 'op.periodic.project_size_reconcile'


async def tick(now: float | None = None) -> TickReport:
    slot = int((time.time() if now is None else now) // SLOT_S)

    async def one(project: TickProject) -> None:
        await start_job_or_busy(project.id, KIND, f'{KIND}:{project.slug}:{slot}')

    return await for_each_project(PROJECT_SIZE_RECONCILE, one, task=TASK)
