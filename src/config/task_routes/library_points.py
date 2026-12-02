"""Task routes of the places-of-interest install job."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.library_points.run': TaskQueues.LIBRARY,
}
