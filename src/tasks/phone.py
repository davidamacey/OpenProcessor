"""The phone's jobs: thin registrations over ``services/phone``: the feed's marking job and the upload drain.

The drain builds the ingest service in its own loop (a worker has no FastAPI app), so it asks for it through a client
factory, as the library's send job does (``src/tasks/library_send.py``)."""

from __future__ import annotations

from typing import Any, Final

from src.services.phone import marks_job, upload_process
from src.tasks import jobs_a_support
from src.tasks.runtime.register import register_job


async def _ingest() -> Any:
    return await jobs_a_support.worker_ingest()


CLIENT_FACTORIES: Final = {upload_process.INGEST_CLIENT: _ingest}

register_job('phone_marks_rule', marks_job.run_job)
register_job('phone_upload_process', upload_process.run_job, client_factories=CLIENT_FACTORIES)
