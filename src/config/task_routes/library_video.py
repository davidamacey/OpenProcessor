"""Task routes of the library video preparations (each kind on its own media queue) and of the prompt pass (the
open-vocabulary queue)."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.library_video.remux': TaskQueues.MEDIA_REMUX,
    'op.library_video.cache': TaskQueues.MEDIA_REMUX,
    'op.library_video.prepare_ahead': TaskQueues.MEDIA_REMUX,
    'op.library_video.storyboard': TaskQueues.MEDIA_REMUX,
    'op.library_video.open_vocab': TaskQueues.OPEN_VOCAB,
    'op.library_video.objects': TaskQueues.LIBRARY,
    'op.library_video.transcode': TaskQueues.MEDIA_TRANSCODE,
}
