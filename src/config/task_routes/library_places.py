"""Task routes of the library's place job."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.library_places.run': TaskQueues.LIBRARY,
}
