"""Job kind of a send to a project: the selected library photos copied through the combine's page step."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


HOUR = 3600

KINDS: tuple[JobKind, ...] = (
    # The job's project is the library the person is in (the dialog follows it through the library's
    # jobs route); the target is named in the parameters. Parts of one send run side by side: the page
    # step's photo and content locks keep every photo once.
    JobKind(
        name='library_send',
        task_name='op.library_send.send',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=6 * HOUR,
        hard_limit_s=6 * HOUR + 900,
        max_queue_wait_s=24 * HOUR,
        auto_resume=True,
    ),
)
