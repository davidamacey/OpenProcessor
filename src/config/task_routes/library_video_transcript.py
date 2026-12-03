"""Task routes of the OpenTranscribe transcript jobs: the media workers send, the library worker sweeps."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.library_video.transcript': TaskQueues.MEDIA_REMUX,
    'op.library_video.transcript_sweep': TaskQueues.LIBRARY,
}
