"""Curation router sub-module: the library's encoder (``{L}`` is ``/library`` of a project).

Thin adapters over :mod:`src.services.library.encoder`. ``GET {L}/encoder`` says which model the
library's photos were embedded with, which one it chose and which ones this install has built;
``PUT {L}/encoder`` (the library's owner) changes the choice and starts the switch;
``POST {L}/encoder/re_embed`` queues the re-embed that moves the library to its chosen encoder (a
switch, never a re-ingest). Every route needs a library project (``409 project_not_library``).
"""

from __future__ import annotations

from fastapi import Depends, Response

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.core.job_start_key import IdempotencyKeyHeader
from src.routers.curation._common import router
from src.routers.curation._project_deps import require_project_owner
from src.schemas.curation.library_encoder import LibraryEncoder, LibraryEncoderChoice
from src.services.library import encoder
from src.services.library.scope import require_library


TAG = 'Library encoder'
LIBRARY = [Depends(require_library)]
OWNER = [Depends(require_library), Depends(require_project_owner)]


@router.get('/library/encoder', response_model=LibraryEncoder, tags=[TAG], dependencies=LIBRARY)
async def get_library_encoder(session: DbSessionDep) -> LibraryEncoder:
    """The model this library's photos were embedded with, the model it chose, the models this
    install has built, and the state of the re-embed between them."""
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
    """Re-embed this library's photos, boxes and objects with the encoder it chose: no
    re-ingest, nothing else changes. 202 when builds were queued; 200 with the status when there is
    nothing to queue. A space of the encoder that the library held and retired is built again from
    nothing. 409 `embedding_capacity_unknown` when the counts cannot be read, 409
    `embedding_space_state` while the old vectors of a wanted space are still being cleared (start
    the re-embed again when that finishes)."""
    answer, queued = await encoder.re_embed(session, current_project_id(), idempotency_key)
    if not queued:
        response.status_code = 200
    return answer


@router.put(
    '/library/encoder',
    response_model=LibraryEncoder,
    status_code=202,
    tags=[TAG],
    dependencies=OWNER,
)
async def choose_library_encoder(
    session: DbSessionDep,
    body: LibraryEncoderChoice,
    response: Response,
    idempotency_key: IdempotencyKeyHeader = None,
) -> LibraryEncoder:
    """Choose this library's encoder (`pe` or `mobileclip`) and start the re-embed to it: no
    re-ingest, no restart. The library's owner only (404 for anyone else). 202 when builds were
    queued; 200 when there was nothing to queue (the library is already on it). 409
    `encoder_fixed` for the built-in library, 409 `encoder_not_built` when this install has not
    built the encoder's models, 409 `revision_conflict` when `expected_revision` is behind, 503
    while the models cannot be loaded; the switch's own refusals are those of `re_embed`."""
    answer, queued = await encoder.choose(session, current_project_id(), body, idempotency_key)
    if not queued:
        response.status_code = 200
    return answer
