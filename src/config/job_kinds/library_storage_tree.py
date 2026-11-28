"""The job kind of the readable folder tree: hard links to the uploaded originals, laid out by the library's
template. One at a time per library; pages of 500 photos with the last key as the checkpoint."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


KINDS: tuple[JobKind, ...] = (
    JobKind(
        name='library_storage_tree',
        task_name='op.library_storage_tree.build',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=60 * 60,
        hard_limit_s=65 * 60,
        max_queue_wait_s=24 * 3600,
        exclusive_group='library_storage_tree',
        auto_resume=True,
        pausable=True,
    ),
)
