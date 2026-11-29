"""The job kind of the places-of-interest download and load (chapter 9, lane L-PL)."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


KINDS: tuple[JobKind, ...] = (
    JobKind(
        name='library_points',
        task_name='op.library_points.run',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=45 * 60,
        hard_limit_s=50 * 60,
        max_queue_wait_s=3600,
        exclusive_group='library_points',
    ),
)
