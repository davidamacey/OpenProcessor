"""Job kinds of the print documents: the automatic layout of a new document and a relayout. A person waits on
it, so it runs on the ``interactive`` queue, never behind the library's long jobs: at most 60 s in the queue,
then it fails with the served "busy, try again". One layout per document is active at a time (its ``print_id``)."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


KINDS: tuple[JobKind, ...] = (
    JobKind(
        name='library_print_layout',
        task_name='op.library_print.layout',
        queue=TaskQueues.INTERACTIVE,
        project_scope='project',
        soft_limit_s=120,
        hard_limit_s=150,
        max_queue_wait_s=60,
        exclusive_group='library_print_layout',
        exclusive_scope='print_id',
    ),
)
