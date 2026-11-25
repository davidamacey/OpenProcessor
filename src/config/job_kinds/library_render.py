"""Job kinds of the library render worker: the beat analysis of a music track, a slideshow render,
and the sweep of stale renders."""

from __future__ import annotations

from typing import Final

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


RENDER_SOFT_LIMIT_S: Final = 45 * 60
"""The longest a render may run: a 60 second 1080p slideshow takes about 3 minutes on the CPU, so this
covers many hundreds of shots; the encode's own timeout is this minus a margin."""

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
    # One render at a time per render id; the worker itself runs one job at a time (-c 1), so a
    # render waits for the renders and analyses queued before it. The encoder (NVENC or libx264) is
    # chosen by the worker's own self-test, not by a card the router picks.
    JobKind(
        name='library_render',
        task_name='op.library_render.render',
        queue=TaskQueues.MEDIA_RENDER,
        project_scope='project',
        soft_limit_s=RENDER_SOFT_LIMIT_S,
        hard_limit_s=RENDER_SOFT_LIMIT_S + 5 * 60,
        max_queue_wait_s=2 * 60 * 60,
        exclusive_group='library_render',
        exclusive_scope='render_id',
        gpu_affinity='none',
    ),
    # Deletes files, so it runs on the library worker, which mounts the state volume read-write;
    # started by a tick and by the render file route when it answers 410.
    JobKind(
        name='library_render_sweep',
        task_name='op.library_render.sweep',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=10 * 60,
        hard_limit_s=12 * 60,
        max_queue_wait_s=10 * 60,
        exclusive_group='library_render_sweep',
        auto_resume=True,
        maintenance=True,
    ),
)
