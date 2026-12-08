"""The job kind of the XMP sidecar export (chapter 4)."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


KINDS: tuple[JobKind, ...] = (
    # Lists of 512 photos, one call of the front each; the last photo key is the checkpoint, so a
    # kill or a pause resumes after it. One export of a project at a time.
    JobKind(
        name='library_sidecar_export',
        task_name='op.library_sidecar.export',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=60 * 60,
        hard_limit_s=65 * 60,
        max_queue_wait_s=24 * 3600,
        exclusive_group='library_sidecar_export',
        auto_resume=True,
        pausable=True,
    ),
)
