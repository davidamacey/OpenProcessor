"""Task routes of the understanding lanes' jobs (the "What is this?" look-up)."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.library_lookup.run': TaskQueues.INTERACTIVE,
}
