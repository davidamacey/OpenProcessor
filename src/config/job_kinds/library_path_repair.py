"""The job kind of the same-path repair: legacy duplicates at one folder key become one photo again
(``docs/design/changed_file_same_photo_plan.md``, section 8).

It shares the ``bulk_ingest`` group, so it never runs beside a source run: a run in flight would send the same
paths while the repair removes their duplicates. It calls the project's ingest route over HTTP as a source run
does, so it has the same API key scope. A killed job starts over: a group already repaired is no group any more.
"""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


HOUR = 3600

KINDS: tuple[JobKind, ...] = (
    JobKind(
        name='library_path_repair',
        task_name='op.library_path_repair.run',
        queue=TaskQueues.LIBRARY_SCAN,
        project_scope='project',
        soft_limit_s=2 * HOUR,
        hard_limit_s=2 * HOUR + 900,
        max_queue_wait_s=24 * HOUR,
        exclusive_group='bulk_ingest',
        auto_resume=True,
        api_scopes=('curation.write',),
        writes_store=True,
    ),
)
