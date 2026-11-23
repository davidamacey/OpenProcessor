"""Job kinds of the library's organising acts: a large act or its undo, and the trash."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


KINDS: tuple[JobKind, ...] = (
    # A bulk act or the undo of one: chunks of 1,000 photos, each with the cursor saved in its own
    # transaction, so a killed job resumes after the last chunk written.
    JobKind(
        name='library_bulk_op',
        task_name='op.library_organise.bulk_op',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=30 * 60,
        hard_limit_s=35 * 60,
        max_queue_wait_s=15 * 60,
        auto_resume=True,
    ),
)
