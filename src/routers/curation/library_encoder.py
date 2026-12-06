"""Curation router sub-module: the library's encoder (``{L}`` is ``/library`` of a project).

Thin adapters over :mod:`src.services.library.encoder`. ``GET {L}/encoder`` says which model the
library's photos were embedded with and whether this install serves it; ``POST {L}/encoder/re_embed``
queues the re-embed that moves the library to the install's encoder (a switch, never a re-ingest).
Every route needs a library project (``409 project_not_library``).
"""

from __future__ import annotations

from fastapi import Depends, Response

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.core.job_start_key import IdempotencyKeyHeader
from src.routers.curation._common import router
from src.schemas.curation.library_encoder import LibraryEncoder
from src.services.library import encoder
from src.services.library.scope import require_library


TAG = 'Library encoder'
LIBRARY = [Depends(require_library)]


@router.get('/library/encoder', response_model=LibraryEncoder, tags=[TAG], dependencies=LIBRARY)
async def get_library_encoder(session: DbSessionDep) -> LibraryEncoder:
    """The model this library's photos were embedded with, the model this install serves, and the
    state of the re-embed between them."""
    return await encoder.status(session, current_project_id())


@router.post(
    '/library/encoder/re_embed',
    response_model=LibraryEncoder,
    status_code=202,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def re_embed_library(
    session: DbSessionDep, response: Response, idempotency_key: IdempotencyKeyHeader = None
) -> LibraryEncoder:
    """Re-embed this library's photos, boxes and objects with the encoder of this install: no
    re-ingest, nothing else changes. 202 when builds were queued; 200 with the status when there is
    nothing to queue. A space of the encoder that the library held and retired is built again from
    nothing. 409 `embedding_capacity_unknown` when the counts cannot be read, 409
    `embedding_space_state` while the old vectors of a wanted space are still being cleared (start
    the re-embed again when that finishes)."""
    answer, queued = await encoder.re_embed(session, current_project_id(), idempotency_key)
    if not queued:
        response.status_code = 200
    return answer
