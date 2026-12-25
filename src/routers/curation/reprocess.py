"""Curation router sub-module: unified reprocess.

``POST /reprocess`` (batch, dry run by default), the thin per-image and
per-item forms (an explicit button: apply by default) and the job status /
cancel routes. All of them build one
:class:`~src.services.curation.reprocess_models.ReprocessRequest` and call
the same :func:`~src.services.curation.reprocess.apply_reprocess`; the lock
rule (human and imported labels and boxes are never written) is enforced
there, not here.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.core.job_start_key import JobStartKey
from src.routers.curation._api_error import api_error
from src.routers.curation._common import RegistryDep, router
from src.routers.curation._reprocess_models import (
    ReprocessJobInfo,
    ReprocessOneRequest,
    ReprocessRequest,
    ReprocessTargets,
    ReprocessWireResponse,
)
from src.services.curation.reprocess import apply_reprocess, items_as_written
from src.services.curation.reprocess_job import job_info
from src.services.curation.reprocess_targets import (
    ReprocessTargetsError,
    item_keys_for_crop_ids,
    item_keys_on_photos,
    photos_for_image_ids,
)
from src.services.jobs import status as job_status
from src.services.jobs.service import cancel_job


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession


async def _service_factory(registry: Any) -> Any:
    from src.services.curation.ingest_service_factory import get_ingest_service

    return await get_ingest_service(registry, stage_models_required=False)


async def _run(
    request: ReprocessRequest, registry: Any, session: AsyncSession
) -> ReprocessWireResponse:
    async def factory() -> Any:
        return await _service_factory(registry)

    try:
        result = await apply_reprocess(request, service_factory=factory, session=session)
    except ReprocessTargetsError as exc:
        raise api_error(422, 'reprocess_targets_invalid', str(exc)) from exc
    return ReprocessWireResponse(**result.model_dump())


async def _with_items(
    result: ReprocessWireResponse, item_keys: list[int], dry_run: bool
) -> ReprocessWireResponse:
    """``result`` plus the target's items as written (not on a dry run)."""
    if dry_run:
        return result
    items = await items_as_written(item_keys)
    return ReprocessWireResponse.model_validate({**result.model_dump(), 'items': items})


@router.post('/reprocess', response_model=ReprocessWireResponse)
async def reprocess_batch(
    body: ReprocessRequest,
    registry: RegistryDep,
    session: DbSessionDep,
    _job_key: JobStartKey = None,
) -> ReprocessWireResponse:
    """Re-run one or more scopes (``detect`` / ``open_vocab`` / ``region`` / ``vlm`` /
    ``embed``) over images, items or a filter. Dry run by default: the
    response counts, per scope, what is selected and what the lock rule
    skips (``locked_skipped``). Detect and embed over many images return a
    ``job`` to poll at ``GET /reprocess/jobs/{job_id}``."""
    return await _run(body, registry, session)


@router.post('/images/{image_id}/reprocess', response_model=ReprocessWireResponse)
async def reprocess_image(
    image_id: str,
    body: ReprocessOneRequest,
    registry: RegistryDep,
    session: DbSessionDep,
    _job_key: JobStartKey = None,
) -> ReprocessWireResponse:
    """The explicit per-image button: apply (``dry_run`` false) by default.
    The response carries the image's items as written."""
    photos = await photos_for_image_ids([image_id])
    if not photos:
        raise api_error(404, 'image_not_found', f'no image {image_id}')
    result = await _run(
        ReprocessRequest(
            targets=ReprocessTargets(image_ids=[image_id]),
            scopes=body.scopes,
            region_mode=body.region_mode,
            dry_run=body.dry_run,
        ),
        registry,
        session,
    )
    return await _with_items(result, await item_keys_on_photos([photos[0].photo_key]), body.dry_run)


@router.post('/crops/{crop_id}/reprocess', response_model=ReprocessWireResponse)
async def reprocess_crop(
    crop_id: str,
    body: ReprocessOneRequest,
    registry: RegistryDep,
    session: DbSessionDep,
    _job_key: JobStartKey = None,
) -> ReprocessWireResponse:
    """The explicit per-item button: apply by default. The response carries
    the item as written; a locked set with nothing to regenerate reports
    ``locked_skipped: 1`` and ``queued: 0``."""
    found = await item_keys_for_crop_ids([crop_id])
    if not found:
        raise api_error(404, 'not_found', f'no item {crop_id}')
    result = await _run(
        ReprocessRequest(
            targets=ReprocessTargets(crop_ids=[crop_id]),
            scopes=body.scopes,
            region_mode=body.region_mode,
            dry_run=body.dry_run,
        ),
        registry,
        session,
    )
    return await _with_items(result, list(found.values()), body.dry_run)


@router.get('/reprocess/jobs/{job_id}', response_model=ReprocessJobInfo)
async def get_reprocess_job(job_id: uuid.UUID, session: DbSessionDep) -> ReprocessJobInfo:
    return await _job_info(session, job_id)


@router.post('/reprocess/jobs/{job_id}/cancel', response_model=ReprocessJobInfo)
async def cancel_reprocess_job(job_id: uuid.UUID, session: DbSessionDep) -> ReprocessJobInfo:
    """Ask a live job to stop after its current slice of images."""
    project = current_project_id()
    await _job_info(session, job_id)
    await cancel_job(session, job_id, project, requested_by='api')
    return await _job_info(session, job_id)


async def _job_info(session: AsyncSession, job_id: uuid.UUID) -> ReprocessJobInfo:
    view = await job_status.get_job(session, job_id, project=current_project_id())
    if view.kind != 'reprocess':
        raise api_error(404, 'not_found', f'no reprocess job {job_id}')
    return job_info(view)
