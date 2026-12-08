"""Task routes of the moved and deleted source files of a library."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {'op.library_source_scan.run': TaskQueues.LIBRARY_SCAN}
