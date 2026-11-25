"""Task routes of the library render worker: every task on the ``media_render`` queue."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.library_music.analyse': TaskQueues.MEDIA_RENDER,
}
