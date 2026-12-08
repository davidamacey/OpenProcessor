"""Keep per-box vectors in step with a person's box edit.

A box vector records the region revision of its item (:mod:`src.db.repos.vectors`), so after an edit
every embeddable box that has a ``box_key`` and no vector at its item's present revision is
"missing". :func:`refresh_box_embeddings` is what every box-edit route calls once the edit has
committed: it deletes the vectors of boxes the edit dropped, reads the missing boxes from the record, has the frame engine embed them (one call per
photo, the photo read by its stored key), and stores the vectors in one transaction under the item
locks, skipping a box that moved while the engine ran. It never fails the edit: a box it could not
embed is counted ``pending`` and the ``embed`` reprocess scope picks it up. A box that exists only
through a claim has no identity row to key a vector on and is not counted.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from typing import TYPE_CHECKING

from src.config.project_context import current_project_id, current_project_key
from src.core.exceptions import EngineUnavailableError
from src.core.logging import get_logger
from src.db.repos.box_vector_sync import boxes_without_current_vector, drop_vectors_of_dropped_boxes
from src.db.repos.embedding_spaces import get_primary_space
from src.db.repos.items import item_keys_by_crop_id, lock_items
from src.db.repos.reindex_reads import ReadDoc, docs_by_keys, item_keys_of_boxes
from src.db.repos.vectors import missing_vector_tables, replace_box_vectors
from src.db.session import async_session_factory, project_tx
from src.domain.content_ref import ContentRef, PhotoFile
from src.domain.embedding_spaces import EmbeddingSpaceError, Target
from src.domain.region_edit_rules import same_box
from src.services.curation.reprocess_gpu_embed import GpuEmbedRoute, app_embed_route, embed_on_gpu
from src.services.embedding_spaces.encoder_guard import require_encoder_for


if TYPE_CHECKING:
    from collections.abc import Iterable

    from src.db.repos.embedding_spaces import SpaceRow

logger = get_logger(__name__)

#: What the encoder and its transport raise; anything else is a bug and surfaces.
_EMBED_ERRORS = (EngineUnavailableError, OSError, RuntimeError, ValueError)
_PHOTOS_IN_FLIGHT = 8
"""Photos sent to the engine at once: bounded, so one large batch edit cannot flood it."""

_Embedded = dict[int, tuple[tuple[float, ...], list[float]]]
"""``box_key`` to the geometry its vector was computed from and the vector."""


def _photo(doc: ReadDoc) -> PhotoFile | None:
    if doc.content_sha256 is None:
        return None
    return PhotoFile(doc.storage_key, ContentRef(doc.size_bytes, doc.imohash, doc.content_sha256))


async def _missing(crop_ids: list[str]) -> tuple[SpaceRow | None, list[ReadDoc]]:
    """The primary box space and the boxes of ``crop_ids`` with no vector at their item's revision.
    The vectors of boxes the edit deleted, or turned to a state that carries none, go first."""
    project = current_project_id()
    lock_key = current_project_key()
    async with async_session_factory()() as session, project_tx(session, project):
        space = await get_primary_space(session, project, Target.BOX)
        if space is None or await missing_vector_tables(session, lock_key, [space]):
            return None, []
        items = await item_keys_by_crop_id(session, project, crop_ids)
        await drop_vectors_of_dropped_boxes(session, lock_key, space, items.values())
        keys = await boxes_without_current_vector(session, project, lock_key, space, items.values())
        return space, await docs_by_keys(session, project, Target.BOX, keys)


async def _embed_photo(
    route: GpuEmbedRoute, photo: PhotoFile, docs: list[ReadDoc], out: _Embedded
) -> None:
    boxes = [d.bbox for d in docs if d.bbox is not None]
    try:
        found = await embed_on_gpu(route, photo, boxes, frame=False)
    except _EMBED_ERRORS as exc:  # the edit stands whatever the encoder does
        logger.warning('box_refresh_embed_failed', error=str(exc))
        return
    if found is None:
        return
    for doc, vector in zip(docs, found.boxes, strict=True):
        if doc.bbox is not None:
            out[doc.key] = (doc.bbox, [float(v) for v in vector])


async def _embed(route: GpuEmbedRoute, docs: list[ReadDoc]) -> _Embedded:
    by_photo: dict[str, list[ReadDoc]] = defaultdict(list)
    files: dict[str, PhotoFile] = {}
    for doc in docs:
        if (file := _photo(doc)) is not None:
            files[doc.storage_key] = file
            by_photo[doc.storage_key].append(doc)
    out: _Embedded = {}
    gate = asyncio.Semaphore(_PHOTOS_IN_FLIGHT)

    async def one(key: str) -> None:
        async with gate:
            await _embed_photo(route, files[key], by_photo[key], out)

    async with asyncio.TaskGroup() as group:
        for key in by_photo:
            group.create_task(one(key))
    return out


async def _store(space: SpaceRow, embedded: _Embedded) -> int:
    """Store the vectors of the boxes that still have the geometry they were embedded at, under the
    item locks (key order, as every writer of a box vector takes them)."""
    project = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        await lock_items(session, await item_keys_of_boxes(session, project, list(embedded)))
        now = await docs_by_keys(session, project, Target.BOX, list(embedded))
        rows = [
            (doc.key, embedded[doc.key][1])
            for doc in now
            if doc.bbox is not None and same_box(embedded[doc.key][0], doc.bbox)
        ]
        return await replace_box_vectors(session, project, space.space_key, rows)


async def refresh_box_embeddings(crop_ids: Iterable[str]) -> dict[str, int]:
    """Embed the boxes of ``crop_ids`` that lack a vector at their item's revision.

    Returns ``{'embedded': n, 'pending': m}``: boxes embedded now, and boxes still without one
    (encoder unavailable, photo unreadable or not hashed yet, the box moved again meanwhile).
    """
    ids = list(dict.fromkeys(crop_ids))
    if not ids:
        return {'embedded': 0, 'pending': 0}
    space, docs = await _missing(ids)
    if space is None or not docs:
        return {'embedded': 0, 'pending': 0}
    route = app_embed_route()
    if route is None:
        return {'embedded': 0, 'pending': len(docs)}
    try:
        await require_encoder_for(Target.BOX)
    except (
        EmbeddingSpaceError
    ) as exc:  # a project of another encoder: the refusal stays a pending count
        logger.warning('box_refresh_refused', error=exc.detail)
        return {'embedded': 0, 'pending': len(docs)}
    embedded = await _embed(route, docs)
    written = await _store(space, embedded) if embedded else 0
    return {'embedded': written, 'pending': len(docs) - written}


__all__ = ['refresh_box_embeddings']
