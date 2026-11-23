"""Task routes of the library's album jobs."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.library_albums.members': TaskQueues.LIBRARY,
}
