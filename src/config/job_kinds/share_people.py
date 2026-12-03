"""Job kind of shared people (chapter 15, lane L-SP): proposing the links of one person of a library to the
persons of the libraries shared with its owner. One at a time per library; each run writes only rows nobody
had, so a run that is started again after a stop finishes the same work."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


KINDS: tuple[JobKind, ...] = (
    JobKind(
        name='share_people_match',
        task_name='op.share_people.match',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=10 * 60,
        hard_limit_s=11 * 60,
        max_queue_wait_s=3600,
        exclusive_group='share_people_match',
    ),
)
