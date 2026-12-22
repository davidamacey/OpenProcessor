"""The job kind of the exclusion sweep (chapter 5, lane L-B2): the search for more photos of an
excluded person. One active sweep per rule; a run changes only what a repeat would leave as it is, so a
killed job resumes."""

from __future__ import annotations

from src.config.job_kinds.kind import NIGHT_WAIT_S, JobKind
from src.config.queue import TaskQueues


KINDS: tuple[JobKind, ...] = (
    JobKind(
        name='library_exclusion_sweep',
        task_name='op.library_exclusion.sweep',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=30 * 60,
        hard_limit_s=35 * 60,
        max_queue_wait_s=NIGHT_WAIT_S,
        exclusive_group='library_exclusion_sweep',
        exclusive_scope='rule_id',
        auto_resume=True,
    ),
)
