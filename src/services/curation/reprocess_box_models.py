"""The ``pose`` and ``obb`` reprocess scopes: run a box model on stored photos whose ledger row says it has not run.

A photo stored while the project's choice had the stage off has the ledger row of the stage ``skipped`` for
``stage_off`` (:mod:`src.domain.staged_analysis`); a person who turned the stage on reads those photos with the
selector ``analysis_skipped``. A photo stored before ``obb`` existed has no row at all and is found by
``analysis_absent`` too (:mod:`src.db.repos.absent_analysis`). Each is sent to the frame engine by its stored key in
one plan (the model's branch, the crop vectors when the choice runs ``embed_crops``, and the crop files of its boxes:
the engine decodes the photo once; nothing decodes here), its boxes become items through the write path ingest uses
(:func:`~src.services.curation.ingest_index.index_items`: class by name, key points or corners, crop vector), and the
photo's ledger row becomes ``done``. A re-run replaces only the detections of that model: the detector's items and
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
    obb_file,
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
    from src.services.curation.ingest_box_models import BoxModelStage
    from src.services.curation.reprocess_models import ReprocessScopeResult

logger = get_logger(__name__)

REPROCESS_SOURCE = 'reprocess'


async def box_model_image(
    service: CurationIngestService, photo: StoredPhoto, scope: BoxModelStage
) -> int:
    """Run the box model of ``scope`` on one stored photo and put its boxes on the record; the number of items the
    run made.

    Raises:
        EngineUnavailableError: the engine cannot take the photo now.
        ValueError: the engine cannot read the photo or the model's branch failed.
        RuntimeError: the record refused the write.
    """
    file = await photo_file_for_key(photo.storage_key)
    if file is None:
        raise ValueError(f'the stored photo is not readable: {photo.storage_key!r}')
    read = pose_file if scope == 'pose' else obb_file
    found = await read(service, file, photo.image_id)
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
    ctx.gpu_frame = found.frame
    outcome = await index_items(
        service,
        ctx,
        found.items,
        replaces=Replaces(box_models=(found.origin.model,)),
        box_models=(found.origin,),
    )
    if outcome.result.status != 'success':
        raise RuntimeError(outcome.result.error or 'index_items failed')
    return len(outcome.created_ids)


async def box_model_chunk(
    service: CurationIngestService,
    scope: BoxModelStage,
    photos: Sequence[StoredPhoto],
    res: ReprocessScopeResult,
) -> None:
    """Run ``scope`` over a chunk of stored photos, accumulating into ``res``; only the photos still waiting for it
    are read.

    Raises:
        EngineUnavailableError: the engine cannot take photos now; nothing was written for the photo it stopped at.
    """
    waiting = await waiting_photos(scope, photos)
    res.add_count('already_done', len(photos) - len(waiting))
    for photo in waiting:
        try:
            made = await box_model_image(service, photo, scope)
        except EngineUnavailableError:
            raise
        except (ValueError, RuntimeError, UpstreamError) as exc:
            logger.warning(
                'reprocess_box_model_failed', scope=scope, image_id=photo.image_id, error=str(exc)
            )
            res.failed += 1
            continue
        res.queued += 1
        res.add_count('created', made)


__all__ = ['REPROCESS_SOURCE', 'box_model_chunk', 'box_model_image']
