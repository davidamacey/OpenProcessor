"""The job kind of the library's place job (chapter 4, lane L-A6): the place of each photo whose
position was set, moved or removed. Each batch is one idempotent transaction, so a killed job
resumes; two runs never overlap."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


KINDS: tuple[JobKind, ...] = (
    JobKind(
        name='library_places',
        task_name='op.library_places.run',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=30 * 60,
        hard_limit_s=35 * 60,
        max_queue_wait_s=3600,
        exclusive_group='library_places',
        auto_resume=True,
    ),
)
