"""Task routes of the calendar sync job."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.library_calendar.sync': TaskQueues.LIBRARY,
}
