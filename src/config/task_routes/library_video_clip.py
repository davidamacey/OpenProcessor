"""Task route of the video clip job: the media transcode queue."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {'op.library_video.clip': TaskQueues.MEDIA_TRANSCODE}
