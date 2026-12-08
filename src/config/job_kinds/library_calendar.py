"""The job kind of the calendar sync (chapter 5, lane L-C2a): one connected account's switched-on
calendars, full then incremental. One active job per account, so the 15-minute tick and a person's "sync
now" never overlap on one account."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


KINDS: tuple[JobKind, ...] = (
    JobKind(
        name='library_calendar_sync',
        task_name='op.library_calendar.sync',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=20 * 60,
        hard_limit_s=25 * 60,
        max_queue_wait_s=3600,
        exclusive_group='library_calendar',
        exclusive_scope='account_id',
        auto_resume=True,
    ),
)
