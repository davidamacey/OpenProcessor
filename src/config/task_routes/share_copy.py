"""Task route of a contributor's copy (chapter 15)."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.share_copy.run': TaskQueues.LIBRARY,
}
