"""``op.periodic.library_exclusion``: the nightly check of the person rules, run from an hourly beat in the
hour the library's local clock reads 02:00 (the library's time zone; none means UTC).

For each library project (under advisory lock ``LIBRARY_EXCLUSION_NIGHTLY``) every enabled person rule gets
one ``exclusion_audit`` row, and a rule that was never audited, whose last audit failed, or whose person
a person has changed since, gets a ``library_exclusion_sweep`` job. The check writes an audit row each time
it runs, so unlike the other two ticks it runs only in that one local hour (a missed hour skips the night),
never in every hour after it. The idempotency key carries the library's date, so a message delivered twice
starts one job, and a rule with a sweep in flight waits for the next night. It comes after the meanings
build (local hour 1) and before the memories build (local hour 3) in every zone.
"""

from __future__ import annotations

import datetime as dt

from src.config.advisory_locks import LIBRARY_EXCLUSION_NIGHTLY
from src.db.session import async_session_factory
from src.services.library import settings as library_settings
from src.services.library.exclusion_sweep import JOB_KIND, nightly_check
from src.services.periodic.runner import (
    TickProject,
    TickReport,
    for_each_project,
    start_job_or_busy,
)


TASK = 'op.periodic.library_exclusion'
HOUR = 2
"""The one local hour in which the night's check runs."""


async def tick(now: dt.datetime | None = None) -> TickReport:
    at = dt.datetime.now(dt.UTC) if now is None else now

    async def one(project: TickProject) -> None:
        if project.record.kind != 'library':
            return
        async with async_session_factory()() as session:
            moment = await library_settings.local_moment(session, project.id, at)
        if moment.hour != HOUR:
            return
        for rule_id in await nightly_check(project.id):
            await start_job_or_busy(
                project.id,
                JOB_KIND,
                f'library_exclusion_sweep:{rule_id}:{moment.day.isoformat()}',
                params={'rule_id': str(rule_id)},
            )

    return await for_each_project(LIBRARY_EXCLUSION_NIGHTLY, one, task=TASK)
