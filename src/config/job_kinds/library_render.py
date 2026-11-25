"""Job kinds of the library render worker: the beat analysis of a music track."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


KINDS: tuple[JobKind, ...] = (
    # One analysis per track at a time. The queue's one worker may be busy with a render (up to
    # RENDER_SOFT_LIMIT_S), so the queue wait covers a whole render ahead of it.
    JobKind(
        name='library_music_analyse',
        task_name='op.library_music.analyse',
        queue=TaskQueues.MEDIA_RENDER,
        project_scope='project',
        soft_limit_s=15 * 60,
        hard_limit_s=17 * 60,
        max_queue_wait_s=60 * 60,
        exclusive_group='library_music_analyse',
        exclusive_scope='track_id',
        gpu_affinity='none',
    ),
)
