"""Task routes of the clean-up page's merge job."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.library_cleanup_merge.run': TaskQueues.LIBRARY,
}
