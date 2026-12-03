"""The job kind of the library zip export: one zip of a selection with its sidecars, written under the store's
exports kind. One at a time per library (a second start while one runs answers ``job_busy``). The job is not
pausable: a repeated run writes the same zip again from its first photo."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


KINDS: tuple[JobKind, ...] = (
    JobKind(
        name='library_zip',
        task_name='op.library_zip.run',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=4 * 3600,
        hard_limit_s=4 * 3600 + 900,
        max_queue_wait_s=24 * 3600,
        exclusive_group='library_zip',
        auto_resume=True,
        writes_store=True,
    ),
)
