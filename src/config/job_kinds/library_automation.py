"""The job kind of the rule run: for each enabled rule of one library, the next photos that reached its trigger, acted
on through the gallery's writers. One at a time per library; the five-minute tick and any other start answer the run
that is live. The run reads at most 10,000 keys per rule and stops between chunks when it is cancelled, so the soft
limit is only the backstop of a hung call."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


KINDS: tuple[JobKind, ...] = (
    JobKind(
        name='library_automation',
        task_name='op.library_automation.run',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=20 * 60,
        hard_limit_s=25 * 60,
        max_queue_wait_s=3600,
        exclusive_group='library_automation',
        auto_resume=True,
    ),
)
