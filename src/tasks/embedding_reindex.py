"""The ``embedding_reindex`` task: binds the re-index logic to the job runtime (embeddings plan 5.5).

The index reads the record and writes the space's vector table through the database; the encoder
owns the frame-engine pool the photos are sent through, and the wrapper closes it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.config.engine_client import queue_class_scope
from src.tasks.runtime.register import register_job


if TYPE_CHECKING:
    from src.tasks.runtime.context import JobContext


async def _reindex_index() -> Any:
    from src.services.embedding_spaces.reindex_vectors import RecordReindexIndex

    return RecordReindexIndex()


async def _encoder() -> Any:
    from src.clients.frame_engine import open_pool
    from src.services.curation.reprocess_gpu_embed import GpuEmbedRoute
    from src.services.embedding_spaces.reindex_encoder import ReindexEncoder

    pool = await open_pool(pool_size=4, max_concurrent=64)
    return ReindexEncoder(GpuEmbedRoute(pool), owned=[pool])


async def embedding_reindex(ctx: JobContext) -> Any:
    from src.services.embedding_spaces.reindex import run_reindex

    index, encoder = await ctx.client('reindex_index'), await ctx.client('encoder')
    with queue_class_scope('backfill'):  # stored photos, encoded again
        return await run_reindex(ctx, index, encoder)


register_job(
    'embedding_reindex',
    embedding_reindex,
    client_factories={'reindex_index': _reindex_index, 'encoder': _encoder},
)
