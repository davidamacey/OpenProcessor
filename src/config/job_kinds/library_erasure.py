"""The job kind of the erasure runner: a subject removed for good (trash, a person, plate text)."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


HOUR = 3600

KINDS: tuple[JobKind, ...] = (
    # One erasure at a time per project: two would lock the same photos in turn for nothing. A trash
    # of 500,000 photos is 500 chunks; a killed job resumes from its erasure_jobs rows.
    JobKind(
        name='library_erasure',
        task_name='op.library_erasure.run',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=3 * HOUR,
        hard_limit_s=3 * HOUR + 900,
        max_queue_wait_s=24 * HOUR,
        exclusive_group='library_erasure',
        auto_resume=True,
        writes_store=True,
    ),
)
