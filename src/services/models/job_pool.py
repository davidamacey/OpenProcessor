"""A worker's pool on the Triton server, so an engine call can load and reload a model on demand.

With ``OP_TRITON_ON_DEMAND=true`` the engine calls (``src/services/engine_inference.py``) ask Triton to load the
models of a plan and, after an idle unload took one, to load it again and run the call once more
(``src/clients/model_residency.py``). They read the Triton pool from ``AppResources``, which the API fills in its
lifespan and the ingest workers fill themselves (``WorkerIngest``). A job that only holds a frame-engine pool
(the video analysis and the text re-read) has none, so it registers :func:`open_triton_pool` as a client factory
and wraps its body in ``job_triton_pool(await triton_pool_if_on_demand(ctx))``. Without the switch nothing loads
or unloads, the factory is never called and the job opens no connection.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from src.clients import model_residency
from src.services.serving_router import open_routed_pool


if TYPE_CHECKING:
    from src.clients.triton_pool_core import AsyncTritonPool
    from src.tasks.runtime.context import JobContext

TRITON_CLIENT: Final = 'triton'


async def open_triton_pool() -> AsyncTritonPool:
    """The pool for this delivery's event loop (a gRPC channel belongs to the loop that opened it); the job
    runtime closes it with the job. Two channels: it only asks readiness and sends loads."""
    return await open_routed_pool(pool_size=2, max_concurrent=8)


async def triton_pool_if_on_demand(ctx: JobContext) -> AsyncTritonPool | None:
    """The job's Triton pool when models load on demand, else ``None`` (the factory is not called)."""
    if not model_residency.on_demand():
        return None
    pool: AsyncTritonPool = await ctx.client(TRITON_CLIENT)
    return pool
