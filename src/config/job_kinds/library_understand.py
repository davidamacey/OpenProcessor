"""The job kinds of chapter 10's understanding lanes that a person waits on: the "What is this?" look-up
on one photo and the reading of a typed question. They run on the ``interactive`` queue (a person is
waiting), never behind the library's memories build: at most 60 s in the queue, then they fail with the
served "busy, try again". One look-up per photo is active at a time; a second press finds the running job.
A question is read by rules in well under a second, so many may run at once. Both results hold what the
person was shown (an answer text, the chips of a question with names of the library) and are cleared
within the hour (``retention.SHORT_RESULT_KINDS``)."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


KINDS: tuple[JobKind, ...] = (
    JobKind(
        name='library_lookup',
        task_name='op.library_lookup.run',
        queue=TaskQueues.INTERACTIVE,
        project_scope='project',
        soft_limit_s=120,
        hard_limit_s=150,
        max_queue_wait_s=60,
        exclusive_group='library_lookup',
        exclusive_scope='image_id',
    ),
    JobKind(
        name='library_search_ask',
        task_name='op.library_search_ask.run',
        queue=TaskQueues.INTERACTIVE,
        project_scope='project',
        soft_limit_s=30,
        hard_limit_s=45,
        max_queue_wait_s=60,
    ),
)
