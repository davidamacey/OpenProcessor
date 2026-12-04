"""Task route of a link's zip (chapter 15)."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.share_zip.run': TaskQueues.LIBRARY,
}
