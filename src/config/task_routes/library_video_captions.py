"""Task route of the video captions job: the media remux queue, where ffmpeg and the read-write store are."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {'op.library_video.captions': TaskQueues.MEDIA_REMUX}
