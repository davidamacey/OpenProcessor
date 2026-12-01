"""Job kinds of the print export: the sweep of stale and superseded outputs."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


KINDS: tuple[JobKind, ...] = (
    # Deletes files, so it runs on the library worker, which mounts the state volume read-write;
    # started by a tick, by an export when it ends and by the output file route when it answers 410.
    JobKind(
        name='library_print_sweep',
        task_name='op.library_print_export.sweep',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=10 * 60,
        hard_limit_s=12 * 60,
        max_queue_wait_s=10 * 60,
        exclusive_group='library_print_sweep',
        auto_resume=True,
        maintenance=True,
    ),
)
