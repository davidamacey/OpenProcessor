"""Task routes of the print documents' layout job: it runs on the ``interactive`` queue."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.library_print.layout': TaskQueues.INTERACTIVE,
}
