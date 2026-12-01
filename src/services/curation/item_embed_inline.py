"""Embed one item inside the request that wrote it (a drawn box, a box edit).

A job would be the wrong tool: a second box drawn while one runs would be refused. The write has
already stood by the time this runs, so a failure leaves the item ``deferred`` with a served message
and never undoes the write; the embed job finishes it later.

The vector is made by the frame engine from the item's current box and stored against the geometry
revision it was computed from (15a section 6.1), through the vectors repository: the old vector of
the item goes and the new one comes in one transaction, and nothing is stored when the box moved
again while the engine ran (that edit embeds its own box). A retried draw whose vector for that
revision is already stored skips the engine call. The engine call holds no database session.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.config.project_context import current_project_id, current_project_key
from src.core.exceptions import EngineUnavailableError
from src.core.logging import get_logger
from src.db.repos.embedding_spaces import get_primary_space
from src.db.repos.item_records import load_item_records
from src.db.repos.items import lock_items
from src.db.repos.photo_reads import CropSource, crop_source
from src.db.repos.vectors import (
    VectorRow,
    has_current_vector,
    missing_vector_tables,
    replace_vectors,
)
from src.db.session import async_session_factory, project_tx
from src.domain.content_ref import ContentRef, PhotoFile
from src.domain.embedding_spaces import EmbeddingSpaceError, Target
from src.domain.embedding_state import DEFERRED, EmbeddingState
from src.domain.item_geometry import crop_revision
from src.domain.wire_ids import to_uuid
from src.services.curation.image_serving import may_read
from src.services.curation.reprocess_gpu_embed import GpuEmbedRoute, app_embed_route, embed_on_gpu
from src.services.embedding_spaces.encoder_guard import require_encoder_for
from src.services.near_duplicates.pending import enqueue_pending


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

logger = get_logger(__name__)

#: What the encoder and its transport raise; anything else is a bug and surfaces.
_EMBED_ERRORS = (EngineUnavailableError, OSError, RuntimeError, ValueError)

NO_ENCODER_MESSAGE = (
    'Saved. The image encoder is not available, so the item is not embedded yet; '
    'run "Embed missing items" to finish it.'
)
EMBED_FAILED_MESSAGE = (
    'Saved. The item could not be embedded just now; run "Embed missing items" to finish it.'
)
MOVED_AGAIN_MESSAGE = 'Saved. The box was changed again while it was embedded; that edit embeds it.'
NO_VECTOR_TABLE_MESSAGE = (
    'Saved, but not embedded. This project predates the record store: create a new project '
    'and ingest again.'
)


@dataclass(frozen=True)
class EmbedOutcome:
    state: EmbeddingState
    message: str | None


def _deferred(message: str) -> EmbedOutcome:
    return EmbedOutcome(DEFERRED, message)


def _photo_file(source: CropSource) -> PhotoFile | None:
    """The photo as the engine reads it; ``None`` for a photo the front has not hashed yet."""
    photo = source.photo
    if photo.content_sha256 is None:
        return None
    return PhotoFile(
        photo.storage_key, ContentRef(photo.size_bytes, photo.imohash, photo.content_sha256)
    )


async def _source_of(crop_id: str) -> CropSource | None:
    """The item with its photo; ``None`` for none and for a photo in the locked folder that this request's
    session has not opened (the engine would read its file): the folder's gate, as ``find_crop`` applies it."""
    async with async_session_factory()() as session, project_tx(session, current_project_id()):
        found = await crop_source(session, current_project_id(), to_uuid(crop_id))
    return found if found is not None and await may_read(found.photo) else None


async def _has_vector(crop: CropSource) -> bool:
    """Whether the item already has a vector of its current box (a retried draw): no engine call then."""
    project = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        space = await get_primary_space(session, project, Target.ITEM)
        lock_key = current_project_key()
        if space is None or await missing_vector_tables(session, lock_key, [space]):
            return False
        return await has_current_vector(session, lock_key, space, crop.item_key, crop.crop_revision)


async def _store(
    session: AsyncSession, crop: CropSource, crop_id: str, vector: list[float]
) -> EmbedOutcome:
    """Replace the item's vector in its primary item space, under the item's row lock, when its box
    is still the one embedded."""
    project = current_project_id()
    if not await lock_items(session, [crop.item_key]):
        return _deferred(EMBED_FAILED_MESSAGE)
    [record] = await load_item_records(session, [crop.item_key])
    if crop_revision(record.state.bbox) != crop.crop_revision:
        return _deferred(MOVED_AGAIN_MESSAGE)
    space = await get_primary_space(session, project, Target.ITEM)
    lock_key = current_project_key()
    if space is None or await missing_vector_tables(session, lock_key, [space]):
        return _deferred(NO_VECTOR_TABLE_MESSAGE)
    await replace_vectors(
        session,
        project,
        lock_key,
        space,
        [VectorRow(crop.item_key, vector, crop.crop_revision)],
    )
    await enqueue_pending(session, project, 'item', [crop_id], 'vector_changed')
    return EmbedOutcome('embedded', None)


async def _vector_of(route: GpuEmbedRoute, crop: CropSource) -> list[float] | None:
    """The engine's vector of the item's box; ``None`` when the photo cannot be read."""
    file = _photo_file(crop)
    if file is None:
        return None
    found = await embed_on_gpu(route, file, [crop.bbox], frame=False)
    return None if found is None else [float(v) for v in found.boxes[0]]


async def embed_item_inline(crop_id: str) -> EmbedOutcome:
    """Embed ``crop_id`` now. ``embedded`` on success; ``deferred`` with the reason otherwise."""
    route = app_embed_route()
    if route is None:
        return _deferred(NO_ENCODER_MESSAGE)
    try:
        await require_encoder_for(Target.ITEM)
    except EmbeddingSpaceError as exc:  # a project of another encoder: the refusal is the message
        logger.warning('inline_embed_refused', crop_id=crop_id, error=exc.detail)
        return _deferred(f'Saved, but not embedded. {exc.detail}')
    crop = await _source_of(crop_id)
    if crop is None:
        return _deferred(EMBED_FAILED_MESSAGE)
    if await _has_vector(crop):
        return EmbedOutcome('embedded', None)
    try:
        vector = await _vector_of(route, crop)
    except _EMBED_ERRORS as exc:  # the write stands whatever the encoder does
        logger.warning('inline_embed_failed', crop_id=crop_id, error=str(exc))
        return _deferred(EMBED_FAILED_MESSAGE)
    if vector is None:
        return _deferred(EMBED_FAILED_MESSAGE)
    async with async_session_factory()() as session, project_tx(session, current_project_id()):
        return await _store(session, crop, crop_id, vector)
