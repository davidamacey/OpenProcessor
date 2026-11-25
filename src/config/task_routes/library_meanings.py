"""Task routes of the library's meanings job."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.library_meanings.run': TaskQueues.LIBRARY,
}
