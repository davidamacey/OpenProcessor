"""Task of a send to a project: a thin registration over the library's send job (the combine's send
job with each page read again through the library's created clauses, then the kept stills of the
selected videos)."""

from __future__ import annotations

from typing import Any, Final

from src.services.library.send_to_project import run_library_send
from src.services.library.video.send_stills import INGEST_CLIENT
from src.tasks import jobs_a_support
from src.tasks.runtime.register import register_job


async def _ingest() -> Any:
    return await jobs_a_support.worker_ingest()


CLIENT_FACTORIES: Final = {INGEST_CLIENT: _ingest}

register_job('library_send', run_library_send, client_factories=CLIENT_FACTORIES)
