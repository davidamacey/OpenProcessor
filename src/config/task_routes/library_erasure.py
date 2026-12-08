"""Task route of the erasure runner: the library queue."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.library_erasure.run': TaskQueues.LIBRARY,
}
