"""Job kinds of the summaries and states derived from the record (15b section 6)."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


KINDS: tuple[JobKind, ...] = (
    JobKind(
        name='sum_compact',
        task_name='op.record_derived.sum_compact',
        queue=TaskQueues.JOBS,
        project_scope='project',
        soft_limit_s=5 * 60,
        hard_limit_s=6 * 60,
        max_queue_wait_s=15 * 60,
        exclusive_group='sum_compact',
    ),
)
