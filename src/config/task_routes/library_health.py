"""Task routes of the library health check."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.library_health.run': TaskQueues.LIBRARY_SCAN,
}
