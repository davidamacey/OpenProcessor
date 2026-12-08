"""Task routes of the library's stack ranking job."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.library_stack_rank.run': TaskQueues.LIBRARY,
}
