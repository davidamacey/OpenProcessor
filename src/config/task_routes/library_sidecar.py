"""Task routes of the XMP sidecar export."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.library_sidecar.export': TaskQueues.LIBRARY,
}
