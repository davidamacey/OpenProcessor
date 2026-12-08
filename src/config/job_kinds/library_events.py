"""The job kind of the library's events and trips (chapter 5, lane L-C1): the segmentation of the
photos by time and place into events and trips. A window is written in steps that each commit, so a
killed job resumes; two runs never overlap."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


KINDS: tuple[JobKind, ...] = (
    JobKind(
        name='library_events_build',
        task_name='op.library_events.run',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=60 * 60,
        hard_limit_s=65 * 60,
        max_queue_wait_s=3600,
        exclusive_group='library_events',
        auto_resume=True,
    ),
)
