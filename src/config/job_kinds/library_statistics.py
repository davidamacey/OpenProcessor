"""The job kind of the library statistics: the counts, bytes, photos per year and photos added per day of one
library, written as one snapshot row. One at a time per library (a refresh while one runs answers that job)."""

from __future__ import annotations

from src.config.job_kinds.kind import NIGHT_WAIT_S, JobKind
from src.config.queue import TaskQueues


KINDS: tuple[JobKind, ...] = (
    JobKind(
        name='library_statistics',
        task_name='op.library_statistics.run',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=15 * 60,
        hard_limit_s=20 * 60,
        max_queue_wait_s=NIGHT_WAIT_S,
        exclusive_group='library_statistics',
        auto_resume=True,
    ),
)
