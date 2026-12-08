"""Job kind of a contributor's copy (chapter 15, lane L-CP): photos of the contributor's own library copied into the
album's library. One at a time per album share (its exclusive scope), at most 35 minutes, at most 2,000 photos."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


KINDS: tuple[JobKind, ...] = (
    JobKind(
        name='share_copy',
        task_name='op.share_copy.run',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=30 * 60,
        hard_limit_s=35 * 60,
        max_queue_wait_s=2 * 3600,
        exclusive_group='share_copy',
        exclusive_scope='share_id',
    ),
)
