"""Task routes of the library zip job."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.library_zip.run': TaskQueues.LIBRARY,
}
