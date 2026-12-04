"""Task route of the video highlight job: the media remux queue."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {'op.library_video.highlight': TaskQueues.MEDIA_REMUX}
