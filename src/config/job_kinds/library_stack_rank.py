"""The job kind of the library's stack ranking (chapter 5, lane L-B3): every group of the current image
run ranked again after the culling profile's weights changed. Each batch is one idempotent transaction,
so a killed job resumes; two runs never overlap."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


KINDS: tuple[JobKind, ...] = (
    JobKind(
        name='library_stack_rank',
        task_name='op.library_stack_rank.run',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=30 * 60,
        hard_limit_s=35 * 60,
        max_queue_wait_s=3600,
        exclusive_group='library_stack_rank',
        auto_resume=True,
    ),
)
