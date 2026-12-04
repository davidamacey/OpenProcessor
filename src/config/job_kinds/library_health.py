"""The job kind of the nightly health check: missing and changed originals, unknown files and leftover derived files of
one library. One at a time per library (a run now while one runs answers that job).

The run starts with the source scan step of the library's folder sources (the same step the hourly ``library_source_scan``
job runs), so it shares that job's exclusive group: the database never holds two active scans of one library.

The run stops by its own deadline, the library's ``health_check_minutes`` (at most 600); the soft limit sits above that,
so the job's own stop comes first and the limit is only the backstop of a hung call.
"""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


HOUR = 3600

KINDS: tuple[JobKind, ...] = (
    JobKind(
        name='library_health',
        task_name='op.library_health.run',
        queue=TaskQueues.LIBRARY_SCAN,
        project_scope='project',
        soft_limit_s=11 * HOUR,
        hard_limit_s=11 * HOUR + 900,
        max_queue_wait_s=24 * HOUR,
        exclusive_group='library_source_scan',
        auto_resume=True,
    ),
)
