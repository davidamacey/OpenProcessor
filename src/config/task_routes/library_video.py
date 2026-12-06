"""Task routes of the library video preparations: each kind on its own media queue."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.library_video.remux': TaskQueues.MEDIA_REMUX,
    'op.library_video.cache': TaskQueues.MEDIA_REMUX,
    'op.library_video.prepare_ahead': TaskQueues.MEDIA_REMUX,
    'op.library_video.storyboard': TaskQueues.MEDIA_TRANSCODE,
    'op.library_video.transcode': TaskQueues.MEDIA_TRANSCODE,
}
