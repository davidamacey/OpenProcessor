"""Job kinds of the library's people service (chapter 4, lane L-P1): the batch grouping of a
library's faces into persons, and the assignment of new faces to them. Both share one exclusive
group, so they never write a project's person edges at the same time; each written chunk is
idempotent, so both resume. The face thumbnail job writes the tiles of the faces they place; it
writes no person edge, so it has a group of its own. It is sliced: after ``slice_s`` it yields, so a long run
of one library does not hold the single library worker against every other project's job."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


KINDS: tuple[JobKind, ...] = (
    JobKind(
        name='library_people_group',
        task_name='op.library_people.group',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=60 * 60,
        hard_limit_s=65 * 60,
        max_queue_wait_s=24 * 3600,
        exclusive_group='library_people',
        auto_resume=True,
    ),
    JobKind(
        name='library_people_assign',
        task_name='op.library_people.assign',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=30 * 60,
        hard_limit_s=35 * 60,
        max_queue_wait_s=3600,
        exclusive_group='library_people',
        auto_resume=True,
    ),
    JobKind(
        name='library_face_thumbs',
        task_name='op.library_people.face_thumbs',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=60 * 60,
        hard_limit_s=65 * 60,
        max_queue_wait_s=24 * 3600,
        exclusive_group='library_face_thumbs',
        auto_resume=True,
        pausable=True,
        slice_s=600,
    ),
)
