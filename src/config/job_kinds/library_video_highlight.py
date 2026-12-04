"""The job kind that chooses the highlight of one library video (chapter 14)."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


# On the remux queue: the loudness is measured by an ffmpeg child, which runs where the media workers are; the
# frame signals come from the database and nothing is written to the store.
KINDS: tuple[JobKind, ...] = (
    JobKind(
        name='library_video_highlight',
        task_name='op.library_video.highlight',
        queue=TaskQueues.MEDIA_REMUX,
        project_scope='project',
        soft_limit_s=10 * 60,
        hard_limit_s=12 * 60,
        max_queue_wait_s=6 * 60 * 60,
        exclusive_group='library_video_highlight',
        exclusive_scope='image_id',
    ),
)
