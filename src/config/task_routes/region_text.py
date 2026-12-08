"""Task routes of text on an object: the re-read, the vote, the purge and the library's plate pass."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.region_text.reread': TaskQueues.LIBRARY,
    'op.region_text.vote': TaskQueues.LIBRARY,
    'op.region_text.purge': TaskQueues.LIBRARY,
    'op.region_text.library_pass': TaskQueues.LIBRARY,
}
