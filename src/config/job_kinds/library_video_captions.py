"""The job kind that stores the caption tracks of one library video (chapter 14)."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


# On the remux queue: the worker that runs ffmpeg for a video mounts the store read-write, and a track is a file
# written under the video's folder there.
KINDS: tuple[JobKind, ...] = (
    JobKind(
        name='library_video_captions',
        task_name='op.library_video.captions',
        queue=TaskQueues.MEDIA_REMUX,
        project_scope='project',
        soft_limit_s=10 * 60,
        hard_limit_s=12 * 60,
        max_queue_wait_s=60 * 60,
        exclusive_group='library_video_captions',
        exclusive_scope='image_id',
    ),
)
