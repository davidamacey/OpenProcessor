"""Task routes of the print export: the sweep, on the ``library`` queue (it deletes files)."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.library_print_export.sweep': TaskQueues.LIBRARY,
}
