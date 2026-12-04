"""Job kind of the moved and deleted source files of a library (chapter 4, N10)."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


HOUR = 3600

KINDS: tuple[JobKind, ...] = (
    # One pass is a listing of the folders and a stat or a fingerprint of what differs; every step is
    # idempotent, so a killed job runs again from the start.
    JobKind(
        name='library_source_scan',
        task_name='op.library_source_scan.run',
        queue=TaskQueues.LIBRARY_SCAN,
        project_scope='project',
        soft_limit_s=2 * HOUR,
        hard_limit_s=2 * HOUR + 900,
        max_queue_wait_s=24 * HOUR,
        exclusive_group='library_source_scan',
        auto_resume=True,
    ),
)
