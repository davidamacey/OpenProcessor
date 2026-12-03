"""Tasks of the OpenTranscribe transcripts: thin registrations over ``services.library.video.transcript_job`` and
``services.periodic.video_transcript``."""

from __future__ import annotations

from src.services.library.video import transcript_job
from src.services.periodic import video_transcript
from src.tasks.runtime.register import register_job


register_job(
    'library_video_transcript',
    transcript_job.run_job,
    client_factories={transcript_job.CLIENT: transcript_job.open_delivery_client},
)
register_job('library_video_transcript_sweep', video_transcript.run_sweep)
