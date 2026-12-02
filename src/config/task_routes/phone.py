"""Task routes of the phone feed's marking job."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.phone.marks_rule': TaskQueues.LIBRARY,
}
