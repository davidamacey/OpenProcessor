"""Job kinds that prepare a library video a browser cannot open as it is, the one that runs the prompt set on its kept
stills, and the follow-up pass that places the object tracks of the analysed videos."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.job_kinds.region_text import GROUP as REGION_TEXT_GROUP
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
    # The sheets of a video's scrubbing previews: one ffmpeg child decoding key frames on NVDEC. The remux worker
    # holds the media card for it (compose `MEDIA_GPU_ID`), so it never waits behind a transcode.
    JobKind(
        name='library_video_storyboard',
        task_name='op.library_video.storyboard',
        queue=TaskQueues.MEDIA_REMUX,
        project_scope='project',
        soft_limit_s=30 * 60,
        hard_limit_s=35 * 60,
        max_queue_wait_s=60 * 60,
        exclusive_group='library_video_storyboard',
        exclusive_scope='image_id',
        writes_store=True,
    ),
    # The active SAM 3 prompt set on a video's kept stills (plan 13 section 4.7): it calls the segmenter one still at a
    # time, up to 900 stills a video, on the open-vocabulary worker, which mounts the store read-only; it writes
    # database rows only.
    JobKind(
        name='library_video_open_vocab',
        task_name='op.library_video.open_vocab',
        queue=TaskQueues.OPEN_VOCAB,
        project_scope='project',
        soft_limit_s=2 * 60 * 60,
        hard_limit_s=2 * 60 * 60 + 15 * 60,
        max_queue_wait_s=6 * 60 * 60,
        exclusive_group='library_video_open_vocab',
        exclusive_scope='image_id',
    ),
    # The follow-up pass over the analysed videos of a library (plan 15 section 4.4): the time and place of every object
    # track. One project-wide job that walks the analysis ledger; it reads and writes rows only, so it runs on the
    # library queue, in the exclusive group of the other writers of readings so no purge or re-read runs beside it.
    JobKind(
        name='library_video_objects',
        task_name='op.library_video.objects',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=2 * 60 * 60,
        hard_limit_s=2 * 60 * 60 + 15 * 60,
        max_queue_wait_s=24 * 60 * 60,
        exclusive_group=REGION_TEXT_GROUP,
        auto_resume=True,
        pausable=True,
        slice_s=600,
    ),
    # The card comes from MEDIA_GPU_ID in compose: 'any_card' would mean "the router picks a frame engine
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
