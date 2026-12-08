"""Job kinds of the print export: the file of a print document, and the sweep of stale outputs."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


EXPORT_SOFT_LIMIT_S = 30 * 60
"""The longest an export may run: the program's own timeout is this minus a margin."""

KINDS: tuple[JobKind, ...] = (
    # One export at a time per library: the crops the job forgets after its file is stored are the
    # ladder-size ones it cut itself, and a second export would find them present (INTERFACE.md fact 4).
    # The queue is the library worker's, which runs the API image that holds the print program.
    JobKind(
        name='library_print_export',
        task_name='op.library_print_export.export',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=EXPORT_SOFT_LIMIT_S,
        hard_limit_s=EXPORT_SOFT_LIMIT_S + 5 * 60,
        max_queue_wait_s=2 * 60 * 60,
        exclusive_group='library_print_export',
        gpu_affinity='none',
        writes_store=True,
    ),
    # Deletes files, so it runs on the library worker, which mounts the store read-write;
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
        writes_store=True,
    ),
)
