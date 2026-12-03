"""The job kinds of the OpenTranscribe transcripts (chapter 14): one video's send and read, and the sweep."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


KINDS: tuple[JobKind, ...] = (
    # Extracts the sound (the ffmpeg child, so the media workers) and sends it, or reads a finished transcript;
    # it never waits for OpenTranscribe, the sweep starts it again. One at a time per video.
    JobKind(
        name='library_video_transcript',
        task_name='op.library_video.transcript',
        queue=TaskQueues.MEDIA_REMUX,
        project_scope='project',
        soft_limit_s=600,
        hard_limit_s=660,
        max_queue_wait_s=6 * 60 * 60,
        exclusive_group='library_video_transcript',
        exclusive_scope='image_id',
        writes_store=True,
    ),
    # The two-minute tick's job: probe the connection, ask about the files sent, start the videos still to send
    # and retry the files left in OpenTranscribe by an erasure. Deployment-wide, one at a time.
    JobKind(
        name='library_video_transcript_sweep',
        task_name='op.library_video.transcript_sweep',
        queue=TaskQueues.LIBRARY,
        project_scope='deployment',
        soft_limit_s=120,
        hard_limit_s=150,
        max_queue_wait_s=10 * 60,
        exclusive_group='library_video_transcript_sweep',
        maintenance=True,
    ),
)
