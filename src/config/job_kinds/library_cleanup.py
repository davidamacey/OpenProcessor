"""The job kind of the clean-up page's merge (chapter 9, lane L-CU): "keep the best, merge the rest" over
more stacks than one request writes. Each stack is one transaction and each page of stacks a checkpoint,
so a killed job resumes; two merges of a project never overlap."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


KINDS: tuple[JobKind, ...] = (
    JobKind(
        name='library_cleanup_merge',
        task_name='op.library_cleanup_merge.run',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=30 * 60,
        hard_limit_s=35 * 60,
        max_queue_wait_s=3600,
        exclusive_group='library_cleanup_merge',
        auto_resume=True,
    ),
)
