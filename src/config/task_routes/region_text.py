"""Task routes of text on an object: the re-read and the vote."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.region_text.reread': TaskQueues.LIBRARY,
    'op.region_text.vote': TaskQueues.LIBRARY,
    'op.region_text.purge': TaskQueues.LIBRARY,
}
