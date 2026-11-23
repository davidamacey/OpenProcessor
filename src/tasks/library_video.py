"""Tasks of the library video preparations: thin registrations over ``services.library.video``."""

from __future__ import annotations

from src.services.library.video import cache_job, remux, transcode
from src.tasks.runtime.register import register_job


register_job('library_video_remux', remux.run)
register_job('library_video_cache', cache_job.run)
register_job('library_video_transcode', transcode.run)
