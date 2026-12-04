"""Task route of the same-path repair: the library queue."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {'op.library_path_repair.run': TaskQueues.LIBRARY_SCAN}
