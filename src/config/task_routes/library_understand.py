"""Task routes of the understanding lanes' jobs (the "What is this?" look-up, the typed question)."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.library_lookup.run': TaskQueues.INTERACTIVE,
    'op.library_search_ask.run': TaskQueues.INTERACTIVE,
}
