"""The re-read, the vote, the purge and the library's plate pass: thin registrations over
``services/curation/region_text_reread``, ``region_text_vote``, ``plate_text_purge`` and
``services/library/plate_job``. The plate pass hands over to the video follow-up pass when it ends
(``services/library/region_chain``)."""

from __future__ import annotations

from typing import Any

from src.services.curation import plate_text_purge, region_text_reread, region_text_vote
from src.services.library import plate_job, region_chain
from src.services.models.job_pool import TRITON_CLIENT, open_triton_pool
from src.tasks.runtime.register import register_job


async def frame_engine_client() -> Any:
    """The image engine's pool for this job's event loop (a gRPC channel belongs to the loop that
    opened it); the runtime closes it with the job. The re-read reads text through it."""
    from src.clients.frame_engine import open_pool

    return await open_pool(pool_size=2, max_concurrent=4)


register_job(
    'region_text_reread',
    region_text_reread.run_reread_job,
    client_factories={
        region_text_reread.ENGINE_CLIENT: frame_engine_client,
        TRITON_CLIENT: open_triton_pool,
    },
)
register_job(
    plate_job.JOB_KIND,
    plate_job.run_job,
    client_factories={
        region_text_reread.ENGINE_CLIENT: frame_engine_client,
        TRITON_CLIENT: open_triton_pool,
    },
    after_end=region_chain.after_pass,
)
register_job('region_text_vote', region_text_vote.run_vote_job)
register_job('plate_text_purge', plate_text_purge.run_purge_job)
