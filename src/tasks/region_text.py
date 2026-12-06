"""The re-read, the vote and the purge of text on an object: thin registrations over
``services/curation/region_text_reread``, ``region_text_vote`` and ``identity_text_purge``."""

from __future__ import annotations

from typing import Any

from src.services.curation import identity_text_purge, region_text_reread, region_text_vote
from src.services.models.job_pool import TRITON_CLIENT, open_triton_pool
from src.tasks.runtime.register import register_job


async def _frame_engine() -> Any:
    """The image engine's pool for this job's event loop (a gRPC channel belongs to the loop that
    opened it); the runtime closes it with the job. The re-read reads text through it."""
    from src.clients.frame_engine import open_pool

    return await open_pool(pool_size=2, max_concurrent=4)


register_job(
    'region_text_reread',
    region_text_reread.run_reread_job,
    client_factories={
        region_text_reread.ENGINE_CLIENT: _frame_engine,
        TRITON_CLIENT: open_triton_pool,
    },
)
register_job('region_text_vote', region_text_vote.run_vote_job)
register_job('identity_text_purge', identity_text_purge.run_purge_job)
