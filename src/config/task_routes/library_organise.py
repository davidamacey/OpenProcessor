"""Task routes of the library's organising acts."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.library_organise.bulk_op': TaskQueues.LIBRARY,
}
