"""The job kind that saves a copy of a library video's trim or highlight (chapter 14)."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


# On the transcode queue, where the encoders are; the card comes from MEDIA_GPU_ID in compose (see
# ``library_video_transcode``). The copy is written to the exports kind of the store.
KINDS: tuple[JobKind, ...] = (
    JobKind(
        name='library_video_clip',
        task_name='op.library_video.clip',
        queue=TaskQueues.MEDIA_TRANSCODE,
        project_scope='project',
        soft_limit_s=30 * 60,
        hard_limit_s=35 * 60,
        max_queue_wait_s=2 * 60 * 60 + 10 * 60,
        exclusive_group='library_video_clip',
        exclusive_scope='image_id',
        gpu_affinity='none',
        writes_store=True,
    ),
)
