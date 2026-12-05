"""Task of a contributor's copy: a thin registration over ``services/sharing/copy``."""

from __future__ import annotations

from typing import Any, Final

from src.services.sharing import copy
from src.tasks import jobs_a_support
from src.tasks.runtime.register import register_job


async def _ingest() -> Any:
    return await jobs_a_support.worker_ingest()


CLIENT_FACTORIES: Final = {copy.INGEST_CLIENT: _ingest}

register_job('share_copy', copy.run_share_copy, client_factories=CLIENT_FACTORIES)
