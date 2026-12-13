"""The job kinds of the phone: the feed's marking job (chapter 16, lane L-SF), which makes every phone hear of the
photos a rule change, the daily reconcile or a near-duplicate run moved into or out of its view (a run only moves
marks again, so a killed job resumes); and ``phone_upload_process``, the one drain per library that analyses the
uploads a phone has handed over (``src/services/phone/upload_process.py``)."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


KINDS: tuple[JobKind, ...] = (
    JobKind(
        name='phone_marks_rule',
        task_name='op.phone.marks_rule',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=30 * 60,
        hard_limit_s=35 * 60,
        max_queue_wait_s=6 * 3600,
        auto_resume=True,
        maintenance=True,
    ),
    # One drain per library claims the rows of ``phone_uploads`` in batches and ends when none is due; the tick
    # (``op.periodic.phone_upload_drain``) starts it again for rows held up or left behind. The slice returns the
    # worker to another library's drain every five minutes and keeps the attempt budget.
    JobKind(
        name='phone_upload_process',
        task_name='op.phone.upload_process',
        queue=TaskQueues.PHONE_INGEST,
        project_scope='project',
        soft_limit_s=30 * 60,
        hard_limit_s=35 * 60,
        max_queue_wait_s=6 * 3600,
        exclusive_group='phone_upload_process',
        auto_resume=True,
        pausable=True,
        slice_s=300,
    ),
)
