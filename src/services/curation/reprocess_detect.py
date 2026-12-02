"""The ``detect`` scope: run the project's detectors again on a stored photo and put the result on
the record.

The photo is read by its key (:mod:`~src.services.curation.engine_detect`; the engine reads the file,
Python decodes nothing). The results go through the write path ingest uses
(:func:`~src.services.curation.ingest_index.index_items`) with a :class:`~.ingest_rerun.Replaces`:
under the photo lock the earlier detections of the service's detectors are deleted and the new ones
attached. A person's claims are separate rows, so an item a person decided finds its subject again
(by id, then by overlap) and keeps its class, box and region set; an item with neither a detection nor
a claim goes. A kept item whose box moved gets its vector rewritten (GEOREV, in ``ingest_index``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.clients import photo_path_keys
from src.core.logging import get_logger
from src.services.curation.engine_detect import (
    detect_file,
    frame_for_items,
    photo_file_for_key,
    reprocess_context,
)
from src.services.curation.ingest_index import index_items
from src.services.curation.ingest_rerun import Replaces


if TYPE_CHECKING:
    from src.db.repos.rerun_reads import StoredPhoto
    from src.services.curation.ingest import CurationIngestService

logger = get_logger(__name__)

REPROCESS_SOURCE = 'reprocess'


async def redetect_image(service: CurationIngestService, photo: StoredPhoto) -> dict[str, int]:
    """Re-detect one stored photo. Returns ``{'refreshed', 'created', 'removed'}`` (the photo's items
    the run found again, made new, and the ones left with no detection or claim); raises on a photo
    the engine cannot read."""
    path = photo_path_keys.kept_location(photo.storage_key)
    file = await photo_file_for_key(photo.storage_key)
    if file is None:
        raise ValueError(f'the stored photo is not readable: {photo.storage_key!r}')
    detection = await detect_file(service, file)
    ctx = await reprocess_context(
        service,
        photo.image_id,
        path,
        file,
        REPROCESS_SOURCE,
        width=detection.width,
        height=detection.height,
        decode_route=detection.decode_route,
    )
    ctx.gpu_frame = await frame_for_items(
        service,
        file,
        detection.items,
        width=ctx.width,
        height=ctx.height,
        image_id=ctx.image_id,
        whole_frame=False,
    )
    outcome = await index_items(service, ctx, detection.items, replaces=Replaces(detectors=True))
    if outcome.result.status != 'success':
        raise RuntimeError(outcome.result.error or 'index_items failed')
    return {
        'refreshed': len(outcome.crop_ids) - len(outcome.created_ids),
        'created': len(outcome.created_ids),
        'removed': outcome.removed,
    }


__all__ = ['REPROCESS_SOURCE', 'redetect_image']
