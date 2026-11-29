"""Task routes of the rule run job."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.library_automation.run': TaskQueues.LIBRARY,
}
