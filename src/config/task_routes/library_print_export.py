"""Task routes of the print export: the file job and the sweep, both on the ``library`` queue."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.library_print_export.export': TaskQueues.LIBRARY,
    'op.library_print_export.sweep': TaskQueues.LIBRARY,
}
