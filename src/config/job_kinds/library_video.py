"""Job kinds that prepare a library video a browser cannot open as it is."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


KINDS: tuple[JobKind, ...] = (
    JobKind(
        name='library_video_remux',
        task_name='op.library_video.remux',
        queue=TaskQueues.MEDIA_REMUX,
        project_scope='project',
        soft_limit_s=30 * 60,
        hard_limit_s=35 * 60,
        max_queue_wait_s=15 * 60,
        exclusive_group='library_video_remux',
        exclusive_scope='video_id',
    ),
)
