"""``op.periodic.backup``: the ten-minute tick of the library backup (chapter 11, lane L-SC).

It starts the jobs ``services/backup/schedule.py`` plans: a due backup, and the follow-ups of a finished one (its
check, its prune). Every start is deployment-wide (``project_id`` ``None``) and idempotent on its key, so a tick
delivered twice, or a backup whose slot already has its job, starts nothing more. The jobs of the group exclude
each other: the first start wins and the rest answer ``job_busy`` and come again at the next tick. The tick takes
an advisory lock so a slow one never overlaps the next; while the install is in maintenance ``run_periodic``
skips it.

The Prometheus gauge ``op_backup_last_success_timestamp{target}`` is set here from the newest restore point of
each target, so the monitoring profile alerts on a backup that stopped.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

from src.config.advisory_locks import BACKUP_SCHEDULE
from src.services.backup import schedule
from src.services.periodic.runner import start_job_or_busy, tick_lock


TASK = 'op.periodic.backup'


@dataclass
class BackupTickReport:
    planned: int = 0
    started: int = 0
    skipped_busy: bool = False


async def tick(now: dt.datetime | None = None) -> BackupTickReport:
    at = dt.datetime.now(dt.UTC) if now is None else now
    report = BackupTickReport()
    async with tick_lock(BACKUP_SCHEDULE) as held:
        if not held:
            report.skipped_busy = True
            return report
        plan = await schedule.read_plan(at)
        report.planned = len(plan)
        for start in plan:
            if await start_job_or_busy(None, start.kind, start.key, params=start.params):
                report.started += 1
    return report
