"""Task routes of the library source scan."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {'op.library_scan.metadata': TaskQueues.LIBRARY_SCAN}
