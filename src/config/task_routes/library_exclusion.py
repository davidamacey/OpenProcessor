"""Task routes of the library's exclusion sweep."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.library_exclusion.sweep': TaskQueues.LIBRARY,
}
