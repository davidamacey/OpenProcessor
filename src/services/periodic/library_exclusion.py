"""``op.periodic.library_exclusion``: the nightly check of the person rules, at 02:00 (UTC) from the beat.

For each library project (under advisory lock ``LIBRARY_EXCLUSION_NIGHTLY``) every enabled person rule gets
one ``exclusion_audit`` row, and a rule that was never audited, whose last audit failed, or whose person
a person has changed since, gets a ``library_exclusion_sweep`` job. The idempotency key carries the date,
so a message delivered twice starts one job, and a rule with a sweep in flight waits for the next night.
"""

from __future__ import annotations

import datetime as dt

from src.config.advisory_locks import LIBRARY_EXCLUSION_NIGHTLY
from src.services.library.exclusion_sweep import JOB_KIND, nightly_check
from src.services.periodic.runner import (
    TickProject,
    TickReport,
    for_each_project,
    start_job_or_busy,
)


TASK = 'op.periodic.library_exclusion'


async def tick(now: dt.datetime | None = None) -> TickReport:
    day = (dt.datetime.now(dt.UTC) if now is None else now).date().isoformat()

    async def one(project: TickProject) -> None:
        if project.record.kind != 'library':
            return
        for rule_id in await nightly_check(project.id):
            await start_job_or_busy(
                project.id,
                JOB_KIND,
                f'library_exclusion_sweep:{rule_id}:{day}',
                params={'rule_id': str(rule_id)},
            )

    return await for_each_project(LIBRARY_EXCLUSION_NIGHTLY, one, task=TASK)
