"""Job kinds of the library source scan (chapter 4): the media of a library's folders, read without decoding a frame."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


KINDS: tuple[JobKind, ...] = (
    JobKind(
        name='library_metadata_scan',
        task_name='op.library_scan.metadata',
        queue=TaskQueues.LIBRARY_SCAN,
        project_scope='project',
        soft_limit_s=30 * 60,
        hard_limit_s=35 * 60,
        max_queue_wait_s=24 * 3600,
        exclusive_group='library_metadata_scan',
        auto_resume=True,
        pausable=True,
        slice_s=600,
    ),
)
