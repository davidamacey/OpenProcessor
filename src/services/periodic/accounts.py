"""``op.periodic.accounts_delete``: carry out the deletion of people whose seven days have ended.

For each person due (A15, ``ix_users_delete_after``) the tick asks the project delete job to take every library
they own, and once none remains makes their row a tombstone (:mod:`src.services.accounts.deletion`). A library
deletes in the background, so a person is usually finished by the next tick. Only one tick runs at a time
(advisory lock ``ACCOUNT_DELETE``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.advisory_locks import ACCOUNT_DELETE
from src.core.logging import get_logger
from src.services.accounts import deletion
from src.services.periodic.runner import tick_lock


if TYPE_CHECKING:
    import datetime as dt

logger = get_logger(__name__)

TASK = 'op.periodic.accounts_delete'


async def tick(*, now: dt.datetime | None = None) -> deletion.DeleteReport:
    async with tick_lock(ACCOUNT_DELETE) as held:
        if not held:
            return deletion.DeleteReport(skipped_busy=True)
        report = await deletion.run_due(now=now)
    logger.info(
        'accounts_delete',
        started=sum(len(v) for v in report.started.values()),
        blocked=sum(len(v) for v in report.blocked.values()),
        tombstoned=len(report.tombstoned),
    )
    return report
