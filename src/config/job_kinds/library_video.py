"""Job kinds that prepare a library video a browser cannot open as it is."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


KINDS: tuple[JobKind, ...] = (
    JobKind(
        name='library_video_remux',
        task_name='op.library_video.remux',
        queue=TaskQueues.MEDIA_REMUX,
        project_scope='project',
        soft_limit_s=30 * 60,
        hard_limit_s=35 * 60,
        max_queue_wait_s=15 * 60,
        exclusive_group='library_video_remux',
        exclusive_scope='image_id',
        writes_store=True,
    ),
    # Deployment-wide, on the remux queue because it removes files and only the media workers
    # mount the store read-write; the periodic tick starts it every 10 minutes.
    JobKind(
        name='library_video_cache',
        task_name='op.library_video.cache',
        queue=TaskQueues.MEDIA_REMUX,
        project_scope='deployment',
        soft_limit_s=10 * 60,
        hard_limit_s=12 * 60,
        max_queue_wait_s=10 * 60,
        exclusive_group='library_video_cache',
        maintenance=True,
        writes_store=True,
    ),
    # Deployment-wide like the cache job, on the remux queue because it starts the versions of every project; the
    # periodic tick starts it every 10 minutes.
    JobKind(
        name='library_video_prepare_ahead',
        task_name='op.library_video.prepare_ahead',
        queue=TaskQueues.MEDIA_REMUX,
        project_scope='deployment',
        soft_limit_s=10 * 60,
        hard_limit_s=12 * 60,
        max_queue_wait_s=10 * 60,
        exclusive_group='library_video_prepare_ahead',
        maintenance=True,
        writes_store=True,
    ),
    # The sheets of a video's scrubbing previews: one ffmpeg child decoding key frames on NVDEC, so it runs on the
    # transcode queue (the worker that has the card), behind at most the transcodes already waiting there.
    JobKind(
        name='library_video_storyboard',
        task_name='op.library_video.storyboard',
        queue=TaskQueues.MEDIA_TRANSCODE,
        project_scope='project',
        soft_limit_s=30 * 60,
        hard_limit_s=35 * 60,
        max_queue_wait_s=2 * 60 * 60 + 10 * 60,
        exclusive_group='library_video_storyboard',
        exclusive_scope='image_id',
        gpu_affinity='none',
        writes_store=True,
    ),
    # The card comes from MEDIA_GPU_ID in compose: 'any_card' would mean "the router picks a Triton
    # server" (src/tasks/runtime/hooks.py), which this worker is not.
    JobKind(
        name='library_video_transcode',
        task_name='op.library_video.transcode',
        queue=TaskQueues.MEDIA_TRANSCODE,
        project_scope='project',
        soft_limit_s=2 * 60 * 60,
        hard_limit_s=2 * 60 * 60 + 5 * 60,
        # one transcode ahead at concurrency 1 must not fail the next by the reaper's queue-wait rule
        max_queue_wait_s=2 * 60 * 60 + 10 * 60,
        exclusive_group='library_video_transcode',
        exclusive_scope='image_id',
        gpu_affinity='none',
        writes_store=True,
    ),
)
