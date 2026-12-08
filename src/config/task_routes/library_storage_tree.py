"""Task routes of the readable folder tree build."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.library_storage_tree.build': TaskQueues.LIBRARY,
}
