"""Task routes of the library statistics job."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.library_statistics.run': TaskQueues.LIBRARY,
}
