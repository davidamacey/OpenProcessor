"""Job kinds of the summaries and states derived from the record (15b section 6)."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


KINDS: tuple[JobKind, ...] = (
    JobKind(
        name='sum_compact',
        task_name='op.record_derived.sum_compact',
        queue=TaskQueues.JOBS,
        project_scope='project',
        soft_limit_s=5 * 60,
        hard_limit_s=6 * 60,
        max_queue_wait_s=15 * 60,
        exclusive_group='sum_compact',
        maintenance=True,
    ),
    # One job for every project, so the recount holds one slot. One REPEATABLE READ transaction a project:
    # a killed run starts again, and a project it had done has nothing left to correct.
    JobKind(
        name='sum_drift_check',
        task_name='op.record_derived.sum_drift_check',
        queue=TaskQueues.JOBS,
        project_scope='deployment',
        soft_limit_s=4 * 3600,
        hard_limit_s=4 * 3600 + 600,
        max_queue_wait_s=24 * 3600,
        exclusive_group='sum_drift_check',
        auto_resume=True,
    ),
    JobKind(
        name='fold_rebuild',
        task_name='op.record_derived.fold_rebuild',
        queue=TaskQueues.JOBS,
        project_scope='project',
        soft_limit_s=30 * 60,
        hard_limit_s=35 * 60,
        max_queue_wait_s=24 * 3600,
        exclusive_group='fold_rebuild',
        auto_resume=True,
        pausable=True,
        slice_s=600,
    ),
    # Recounts the counted tables of one project and adds the difference to the kept data sizes
    # (M16); read-only until the final correction, so a killed job runs again from the start.
    JobKind(
        name='project_size_reconcile',
        task_name='op.record_derived.project_size_reconcile',
        queue=TaskQueues.JOBS,
        project_scope='project',
        soft_limit_s=2 * 3600,
        hard_limit_s=2 * 3600 + 600,
        max_queue_wait_s=24 * 3600,
        exclusive_group='project_size_reconcile',
        maintenance=True,
    ),
)
