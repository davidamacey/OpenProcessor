"""The job kind of the phone feed (chapter 16, lane L-SF): the marking job that makes every phone hear
of the photos a rule change, the daily reconcile or a near-duplicate run moved into or out of its view.
A run only moves marks again, so a killed job resumes."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


KINDS: tuple[JobKind, ...] = (
    JobKind(
        name='phone_marks_rule',
        task_name='op.phone.marks_rule',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=30 * 60,
        hard_limit_s=35 * 60,
        max_queue_wait_s=6 * 3600,
        auto_resume=True,
        maintenance=True,
    ),
)
