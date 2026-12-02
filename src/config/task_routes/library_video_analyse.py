"""Task route of the video analysis job: its own queue, consumed by ``media-analyse-worker``."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {'op.library_video.analyse': TaskQueues.MEDIA_ANALYSE}
