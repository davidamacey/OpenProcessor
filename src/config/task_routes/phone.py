"""Task routes of the phone jobs: the feed's marking job and the upload drain."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.phone.marks_rule': TaskQueues.LIBRARY,
    'op.phone.upload_process': TaskQueues.PHONE_INGEST,
}
