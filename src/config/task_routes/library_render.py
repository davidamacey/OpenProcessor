"""Task routes of the library render worker: the music analysis and the render on the
``media_render`` queue, the sweep on the ``library`` queue (it deletes files)."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.library_music.analyse': TaskQueues.MEDIA_RENDER,
    'op.library_render.render': TaskQueues.MEDIA_RENDER,
    'op.library_render.sweep': TaskQueues.LIBRARY,
}
