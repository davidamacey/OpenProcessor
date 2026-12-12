"""The ``pose`` reprocess scope: run the pose model on stored photos whose ledger row says the stage was off (or waits).

A photo stored while the project's choice had ``pose`` off has the ledger row ``pose`` ``skipped`` for ``stage_off``
(:mod:`src.domain.staged_analysis`); a person who turned the stage on reads those photos with the selector
``analysis_skipped: ["pose"]``. Each is sent to the frame engine by its stored key with only the ``pose`` branch (the
engine decodes; nothing decodes here), its people become items through the write path ingest uses
(:func:`~src.services.curation.ingest_index.index_items`: class by name, key points, crop vector), and the photo's
ledger row becomes ``done``. A re-run replaces only the detections of the pose model: the detector's items and
every claim of a person stay as they are (:class:`~src.services.curation.ingest_rerun.Replaces`).

A photo whose row stopped waiting meanwhile (another run, an ingest) is counted ``already_done`` and left alone.
An engine that is down is not a fact about the photo: the pass raises
:class:`~src.core.exceptions.EngineUnavailableError` and every row stays as it was.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.clients import photo_path_keys
from src.core.exceptions import EngineUnavailableError
from src.core.logging import get_logger
from src.services.curation.engine_detect import (
    frame_for_items,
    photo_file_for_key,
    pose_file,
    reprocess_context,
)
from src.services.curation.ingest_index import index_items
from src.services.curation.ingest_rerun import Replaces
from src.services.curation.reprocess_analysis import waiting_photos
from src.utils.upstream_errors import UpstreamError


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.db.repos.rerun_reads import StoredPhoto
    from src.services.curation.ingest import CurationIngestService
    from src.services.curation.reprocess_models import ReprocessScopeResult

logger = get_logger(__name__)

REPROCESS_SOURCE = 'reprocess'


async def pose_image(service: CurationIngestService, photo: StoredPhoto) -> int:
    """Find the people of one stored photo and put them on the record; the number of items the run made.

    Raises:
        EngineUnavailableError: the engine cannot take the photo now.
        ValueError: the engine cannot read the photo or its pose branch failed.
        RuntimeError: the record refused the write.
    """
    file = await photo_file_for_key(photo.storage_key)
    if file is None:
        raise ValueError(f'the stored photo is not readable: {photo.storage_key!r}')
    found = await pose_file(service, file)
    ctx = await reprocess_context(
        service,
        photo.image_id,
        photo_path_keys.kept_location(photo.storage_key),
        file,
        REPROCESS_SOURCE,
        width=found.width,
        height=found.height,
        decode_route=found.decode_route,
    )
    ctx.gpu_frame = await frame_for_items(
        service,
        file,
        found.items,
        width=ctx.width,
        height=ctx.height,
        image_id=ctx.image_id,
        whole_frame=False,
    )
    outcome = await index_items(
        service,
        ctx,
        found.items,
        replaces=Replaces(pose_model=found.origin.model),
        pose=found.origin,
    )
    if outcome.result.status != 'success':
        raise RuntimeError(outcome.result.error or 'index_items failed')
    return len(outcome.created_ids)


async def pose_chunk(
    service: CurationIngestService, photos: Sequence[StoredPhoto], res: ReprocessScopeResult
) -> None:
    """Run the scope over a chunk of stored photos, accumulating into ``res``; only the photos whose ledger row
    still waits are read.

    Raises:
        EngineUnavailableError: the engine cannot take photos now; nothing was written for the photo it stopped at.
    """
    waiting = await waiting_photos('pose', photos)
    res.add_count('already_done', len(photos) - len(waiting))
    for photo in waiting:
        try:
            made = await pose_image(service, photo)
        except EngineUnavailableError:
            raise
        except (ValueError, RuntimeError, UpstreamError) as exc:
            logger.warning('reprocess_pose_failed', image_id=photo.image_id, error=str(exc))
            res.failed += 1
            continue
        res.queued += 1
        res.add_count('created', made)


__all__ = ['REPROCESS_SOURCE', 'pose_chunk', 'pose_image']
