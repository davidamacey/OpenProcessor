"""Task route of shared people (chapter 15)."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.share_people.match': TaskQueues.LIBRARY,
}
