"""The job kind of the library's meanings (chapter 5, lane L-C7b): score the photos' frame vectors against the
phrases of the meaning set and store the matches. A batch commits whole and the work list is the ledger, so
a killed or paused job resumes where it was; two builds of one library never overlap."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


KINDS: tuple[JobKind, ...] = (
    JobKind(
        name='library_meanings_build',
        task_name='op.library_meanings.run',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=2 * 60 * 60,
        hard_limit_s=2 * 60 * 60 + 300,
        max_queue_wait_s=3600,
        exclusive_group='library_meanings',
        auto_resume=True,
    ),
)
