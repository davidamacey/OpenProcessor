"""Job kinds of the burned copies of what leaves the account (plan 15 sections 4.10 and 4.11): ``privacy_redact``
makes the pictures of up to 200 copies, ``outbound_sweep`` removes the copies nothing will serve again, and
``privacy_video_burn`` makes one video's copy on the ``media_transcode`` worker, which owns NVDEC and NVENC (its limits
are the HLS transcode's). All write under the store's ``exports`` kind."""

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
    JobKind(
        name='privacy_video_burn',
        task_name='op.privacy_video_burn.run',
        queue=TaskQueues.MEDIA_TRANSCODE,
        project_scope='project',
        soft_limit_s=2 * 60 * 60,
        hard_limit_s=2 * 60 * 60 + 5 * 60,
        # one burn ahead at concurrency 1 must not fail the next by the reaper's queue-wait rule
        max_queue_wait_s=2 * 60 * 60 + 10 * 60,
        exclusive_group='privacy_video_burn',
        exclusive_scope='image_id',
        gpu_affinity='none',
        auto_resume=True,
        writes_store=True,
    ),
)
