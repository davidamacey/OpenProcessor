"""Curation router sub-module — item (crop) label, move and flag-new-class writes."""

from __future__ import annotations

from typing import Any

from fastapi import HTTPException
from fastapi.responses import JSONResponse

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.core.job_start_key import JobStartKey
from src.db.session import project_tx
from src.routers.curation._common import RegistryDep, get_class_registry, router
from src.routers.curation._crop_write_models import (
    CropBatchLabelRequest,
    CropFlagNewClassRequest,
    CropLabelRequest,
    CropLabelResponse,
    CropMoveRequest,
)
from src.routers.curation._selection import selected_crop_ids
from src.routers.curation._selection_write_models import LabelOpAccepted, SelectionDryRunResponse
from src.services.clustering.serving_cluster import serving_cluster_partition
from src.services.curation.label_ops.record import (
    builder_for,
    start as start_relabel,
    write_recorded,
)
from src.services.curation.label_ops.store import NewLabelOp
from src.services.curation.new_class_resolve import flag_items
from src.services.record.human import HUMAN_LABEL_WRITER


@router.put('/crops/{crop_id}/label', response_model=CropLabelResponse)
async def label_crop(
    crop_id: str,
    payload: CropLabelRequest,
    registry: RegistryDep,
) -> dict[str, Any]:
    """Set the validated class on a single item, as a recorded label operation.

    The write is synchronous: the operation's record is written in this request (the same
    record, tagging and undo as a bulk label, with no job behind it) and ``op_id`` is
    answered. ``POST /label_ops/{op_id}/undo`` restores the previous class and the operation
    shows in ``GET /label_ops``. ``404`` for an unknown item.
    """
    reg = await registry.snapshot()
    if not reg.validate_id(payload.class_id):
        raise HTTPException(status_code=400, detail=f'unknown class_id {payload.class_id}')
    entry = reg.get(payload.class_id)
    class_name = entry.class_name if entry is not None else ''

    spec = {
        'kind': 'label',
        'class_id': payload.class_id,
        'class_name': class_name,
        'label_source': payload.label_source,
        'writer': HUMAN_LABEL_WRITER,
    }
    out = await write_recorded(
        [crop_id],
        op=NewLabelOp(
            kind='label',
            writer=HUMAN_LABEL_WRITER,
            class_name=class_name,
            class_id=payload.class_id,
            label_source=payload.label_source,
            target='crop_ids',
            selected=1,
        ),
        build_for=builder_for(spec),
        job_id=None,
    )
    if not out['updated']:
        raise HTTPException(status_code=404, detail=f'crop not found: {crop_id}')
    return {
        'crop_id': crop_id,
        'class_id': payload.class_id,
        'class_name': class_name,
        'op_id': out['op_id'],
    }


async def _queue_relabel(
    session: Any, ids: list[str], *, op: NewLabelOp, spec: dict[str, Any]
) -> dict[str, Any] | JSONResponse:
    """Queue the recorded relabel job: 202 with the job id and the ``op_id``."""
    op_id, job = await start_relabel(session, current_project_id(), op=op, spec=spec, ids=ids)
    return JSONResponse(
        status_code=202,
        content={'op_id': str(op_id), 'job_id': str(job.id), 'status': 'queued'},
    )


@router.put(
    '/crops/batch_label',
    response_model=None,
    responses={
        200: {'model': SelectionDryRunResponse},
        202: {'model': LabelOpAccepted},
    },
)
async def batch_label_crops(
    payload: CropBatchLabelRequest, session: DbSessionDep, _job_key: JobStartKey = None
) -> Any:
    """Bulk label many crops with a single class_id.

    The write is queued as a recorded operation (202 with the job id and the ``op_id``);
    each item gets a class claim, so the operation can be undone by id.
    """
    reg = await get_class_registry().snapshot()
    if not reg.validate_id(payload.class_id):
        raise HTTPException(status_code=400, detail=f'unknown class_id {payload.class_id}')
    entry = reg.get(payload.class_id)
    class_name = entry.class_name if entry is not None else ''

    ids = await selected_crop_ids(session, payload)
    if payload.dry_run:
        return {'dry_run': True, 'selected': len(ids)}
    if not ids:
        return {'op_id': None, 'job_id': None, 'status': None}

    return await _queue_relabel(
        session,
        ids,
        op=NewLabelOp(
            kind='label',
            writer='human:batch_label_crops',
            class_name=class_name,
            class_id=payload.class_id,
            label_source=payload.label_source,
            target='crop_ids' if payload.crop_ids is not None else 'selection',
            selected=len(ids),
        ),
        spec={
            'kind': 'label',
            'class_id': payload.class_id,
            'class_name': class_name,
            'label_source': payload.label_source,
            'writer': 'human:batch_label_crops',
        },
    )


@router.post(
    '/crops/move',
    response_model=None,
    responses={
        200: {'model': SelectionDryRunResponse},
        202: {'model': LabelOpAccepted},
    },
)
async def move_crops(
    payload: CropMoveRequest, session: DbSessionDep, _job_key: JobStartKey = None
) -> Any:
    """Move crops into a cluster of the serving item partition.

    Placement only: the crops join the cluster (``cluster_assigned_by='edit'``), a human-owned
    class is cleared (the human just said it isn't that class), a machine suggestion is kept,
    and nothing is validated; the cluster's class comes from a label. ``400`` when
    ``cluster_uid`` is not a cluster of the serving partition (none serving, or another
    partition's); nothing is written.
    """
    project = current_project_id()
    async with project_tx(session, project):
        partition_id = await serving_cluster_partition(
            session, project=project, target='item', cluster_uid=payload.cluster_uid
        )
    if partition_id is None:
        raise HTTPException(
            status_code=400,
            detail=f'unknown cluster {payload.cluster_uid} in the serving partition',
        )
    ids = await selected_crop_ids(session, payload)
    if payload.dry_run:
        return {'dry_run': True, 'selected': len(ids)}
    if not ids:
        return {'op_id': None, 'job_id': None, 'status': None}

    return await _queue_relabel(
        session,
        ids,
        op=NewLabelOp(
            kind='move',
            writer='human:move_crops',
            class_name=None,
            class_id=None,
            target_cluster_uid=str(payload.cluster_uid),
            target='crop_ids' if payload.crop_ids is not None else 'selection',
            selected=len(ids),
        ),
        spec={
            'kind': 'move',
            'partition_id': str(partition_id),
            'target_uid': str(payload.cluster_uid),
        },
    )


@router.post('/crops/flag_new_class')
async def flag_new_class(payload: CropFlagNewClassRequest) -> dict[str, Any]:
    """Flag crops as needing a new class label (curator queue).

    Source imagery can contain object types beyond the current class
    registry. Labelers flag a crop; a curator later batch-reviews the
    queue, decides if a new class warrants creation via
    ``POST /curation/classes``, and labels the flagged crops. Each flag is a claim
    of one ``flag_new_class`` operation; ``errors`` counts the crops that no longer exist.
    """
    if not payload.crop_ids:
        return {'updated': 0}
    done = await flag_items(payload.crop_ids, note=payload.note)
    return {'flagged': len(done.flagged), 'errors': len(done.missing)}
