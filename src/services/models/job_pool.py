"""A worker's pool on the Triton server, so an engine call can load and reload a model on demand.

With ``OP_TRITON_ON_DEMAND=true`` (and for the models of the inactive embedding family on any install) the engine
calls (``src/services/engine_inference.py``) ask Triton to load the models of a plan and, after an idle unload took
one, to load it again and run the call once more (``src/clients/model_residency.py``). They read the Triton pool from ``AppResources``, which the API fills in its
lifespan and the ingest workers fill themselves (``WorkerIngest``). A job that only holds a frame-engine pool
(the video analysis and the text re-read) has none, so it registers :func:`open_triton_pool` as a client factory
and wraps its body in ``job_triton_pool(await triton_pool_for_job(ctx))``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from src.services.serving_router import open_routed_pool


if TYPE_CHECKING:
    from src.clients.triton_pool_core import AsyncTritonPool
    from src.tasks.runtime.context import JobContext

TRITON_CLIENT: Final = 'triton'


async def open_triton_pool() -> AsyncTritonPool:
    """The pool for this delivery's event loop (a gRPC channel belongs to the loop that opened it); the job
    runtime closes it with the job. Two channels: it only asks readiness and sends loads."""
    return await open_routed_pool(pool_size=2, max_concurrent=8)


async def triton_pool_for_job(ctx: JobContext) -> AsyncTritonPool:
    """The job's Triton pool. The models of the embedding family ``OP_CORE_ENCODER`` does not name load on
    demand on every install (``model_residency.inactive_encoder_models``), and a library may use that
    family, so a job that calls the engine always has the pool a load needs (two channels, closed with the job)."""
    pool: AsyncTritonPool = await ctx.client(TRITON_CLIENT)
    return pool
