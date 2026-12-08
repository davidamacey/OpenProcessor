"""Job kinds of the library's albums: a large add to or removal from an album."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


KINDS: tuple[JobKind, ...] = (
    # One operation written in chunks of 1,000 photos, resumed on the same operation after a kill;
    # two acts on one album serialise on the album's lock.
    JobKind(
        name='library_album_members',
        task_name='op.library_albums.members',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=30 * 60,
        hard_limit_s=35 * 60,
        max_queue_wait_s=24 * 3600,
        auto_resume=True,
    ),
)
