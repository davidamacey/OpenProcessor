"""Job kind of a link's zip (chapter 15, lane L-SL): the zip of the photos a public link serves. One at a time per
link (its exclusive scope), at most 35 minutes; the file goes under the store's exports kind, so every service that
consumes the queue mounts the store read-write."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


KINDS: tuple[JobKind, ...] = (
    JobKind(
        name='share_zip',
        task_name='op.share_zip.run',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=30 * 60,
        hard_limit_s=35 * 60,
        max_queue_wait_s=2 * 3600,
        exclusive_group='share_zip',
        exclusive_scope='link_id',
        writes_store=True,
    ),
)
