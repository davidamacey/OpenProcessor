"""The job kind that analyses one library video through the video engine (chapter 14)."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


# Sliced: a slice is 30 minutes of one video's windows, then the job gives way (``Yield``) and resumes at
# ``library_videos.analysed_to_s``. A slice ends at a window boundary, so the soft limit clears it by the
# longest wait for a window (the kind's own rule: slice + one VLM request) and more.
KINDS: tuple[JobKind, ...] = (
    JobKind(
        name='library_video_analyse',
        task_name='op.library_video.analyse',
        queue=TaskQueues.MEDIA_ANALYSE,
        project_scope='project',
        soft_limit_s=2_400,
        hard_limit_s=2_700,
        max_queue_wait_s=6 * 60 * 60,
        exclusive_group='library_video_analyse',
        exclusive_scope='image_id',
        pausable=True,
        slice_s=1_800,
        writes_store=True,
    ),
)
