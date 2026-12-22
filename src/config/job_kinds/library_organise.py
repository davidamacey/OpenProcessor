"""Job kinds of the library's organising acts: a large act or its undo, and the trash."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


HOUR = 3600

KINDS: tuple[JobKind, ...] = (
    # A bulk act or the undo of one: chunks of 1,000 photos, each with the cursor saved in its own
    # transaction, so a killed job resumes after the last chunk written. A person waits on it, so it
    # runs on the interactive queue, not behind the library queue's hours-long jobs.
    JobKind(
        name='library_bulk_op',
        task_name='op.library_organise.bulk_op',
        queue=TaskQueues.INTERACTIVE,
        project_scope='project',
        soft_limit_s=30 * 60,
        hard_limit_s=35 * 60,
        max_queue_wait_s=24 * HOUR,
        auto_resume=True,
    ),
    # Emptying the trash and the daily expiry run the erasure runner (subject ``trash``) and share a
    # group, so one of them runs per library; a killed job resumes from the runner's rows.
    JobKind(
        name='library_trash_empty',
        task_name='op.library_organise.trash_empty',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=3 * HOUR,
        hard_limit_s=3 * HOUR + 900,
        max_queue_wait_s=24 * HOUR,
        exclusive_group='library_trash',
        auto_resume=True,
        writes_store=True,
    ),
    JobKind(
        name='library_trash_expire',
        task_name='op.library_organise.trash_expire',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=3 * HOUR,
        hard_limit_s=3 * HOUR + 900,
        max_queue_wait_s=24 * HOUR,
        exclusive_group='library_trash',
        auto_resume=True,
        writes_store=True,
    ),
)
