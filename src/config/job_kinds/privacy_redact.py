"""Job kinds of the burned copies of what leaves the account (plan 15 section 4.10): ``privacy_redact`` makes the
pictures of up to 200 copies, ``outbound_sweep`` removes the copies nothing will serve again. Both write under the
store's ``exports`` kind, so every service that consumes the library queue mounts the store read-write."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


KINDS: tuple[JobKind, ...] = (
    JobKind(
        name='privacy_redact',
        task_name='op.privacy_redact.run',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=30 * 60,
        hard_limit_s=32 * 60,
        max_queue_wait_s=60 * 60,
        auto_resume=True,
        writes_store=True,
    ),
    JobKind(
        name='outbound_sweep',
        task_name='op.outbound_sweep.run',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=60 * 60,
        hard_limit_s=60 * 60 + 300,
        max_queue_wait_s=24 * 60 * 60,
        exclusive_group='outbound_sweep',
        auto_resume=True,
        maintenance=True,
        writes_store=True,
    ),
)
