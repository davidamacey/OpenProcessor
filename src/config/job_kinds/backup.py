"""The job kinds of the library backup (chapter 11). Every kind shares the exclusive group ``backup``: a backup, a
verify, a prune and a restore never overlap, because each locks the repository or the database it reads. The queue
``backup`` is consumed only by ``backup-worker``.

``backup_run`` copies the files, the database and the settings of one target. Its soft limit is the sum of the run's
restic calls (``services/backup/runs.py``: 8 h of files, 2 h of dump, 1 h of the last pass) plus room.
``backup_verify`` reads the next share of a repository and restores the newest copy on the scratch server and counts it
when a restore test is due; its limit covers a repository read of 6 h, a dump of 2 h and a restore of 4 h.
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
    JobKind(
        name='backup_prune',
        task_name='op.backup.prune',
        queue=TaskQueues.BACKUP,
        project_scope='deployment',
        soft_limit_s=5 * HOUR,
        hard_limit_s=5 * HOUR + 900,
        max_queue_wait_s=24 * HOUR,
        exclusive_group='backup',
    ),
    JobKind(
        name='backup_verify',
        task_name='op.backup.verify',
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
        writes_store=True,
    ),
    # Undo hands the kept database to the executor; discard drops it: statements, not hours.
    JobKind(
        name='backup_restore_finish',
        task_name='op.backup.restore_finish',
        queue=TaskQueues.BACKUP,
        project_scope='deployment',
        soft_limit_s=HOUR,
        hard_limit_s=HOUR + 900,
        max_queue_wait_s=HOUR,
        exclusive_group='backup',
    ),
)
