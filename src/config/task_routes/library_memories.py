"""Task routes of the library's memories job."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.library_memories.run': TaskQueues.LIBRARY,
}
