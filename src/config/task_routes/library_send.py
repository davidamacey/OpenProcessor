"""Task route of a send to a project."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.library_send.send': TaskQueues.LIBRARY,
}
