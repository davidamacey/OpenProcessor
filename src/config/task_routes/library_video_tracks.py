"""Task route of the face tracks job: the media analysis queue, no GPU."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {'op.library_video.tracks': TaskQueues.MEDIA_ANALYSE}
