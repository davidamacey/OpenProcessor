"""The job kind that makes the face tracks of one analysed video (chapter 14)."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


KINDS: tuple[JobKind, ...] = (
    JobKind(
        name='library_video_tracks',
        task_name='op.library_video.tracks',
        queue=TaskQueues.MEDIA_ANALYSE,
        project_scope='project',
        soft_limit_s=600,
        hard_limit_s=660,
        max_queue_wait_s=6 * 60 * 60,
        exclusive_group='library_video_tracks',
        exclusive_scope='image_id',
    ),
)
