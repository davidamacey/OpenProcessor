"""The job kinds of the library backup (chapter 11). Every kind shares the exclusive group ``backup``: a backup, a
verify, a prune and a restore never overlap, because each locks the repository or the database it reads. The queue
``backup`` is consumed only by ``backup-worker``.

``backup_run`` copies the files, the database and the settings of one target. Its soft limit is the sum of the run's
restic calls (``services/backup/runs.py``: 8 h of files, 2 h of dump, 1 h of the last pass) plus room.
"""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


HOUR = 3600

KINDS: tuple[JobKind, ...] = (
    JobKind(
        name='backup_run',
        task_name='op.backup.run',
        queue=TaskQueues.BACKUP,
        project_scope='deployment',
        soft_limit_s=12 * HOUR,
        hard_limit_s=12 * HOUR + 900,
        max_queue_wait_s=24 * HOUR,
        exclusive_group='backup',
    ),
    # The restore's prepare: restic dump (2 h) and pg_restore with the migrations (6 h), dump_restore's bounds.
    JobKind(
        name='backup_restore',
        task_name='op.backup.restore',
        queue=TaskQueues.BACKUP,
        project_scope='deployment',
        soft_limit_s=9 * HOUR,
        hard_limit_s=9 * HOUR + 900,
        max_queue_wait_s=HOUR,
        exclusive_group='backup',
    ),
)
