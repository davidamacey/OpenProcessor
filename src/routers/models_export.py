"""
Model upload and export routes.

- POST /models/upload - Upload custom YOLO model (.pt or .onnx file)
- POST /models/{name}/export - Convert an uploaded model again, as a new version
- GET /models/export/{task_id} - Get export task status
- GET /models/exports - List all export tasks

The conversion runs in the model-export worker (the export image), not in the API: these
routes start a ``model_export`` job for it and answer 503 when no worker consumes the
``gpu_export`` queue (on every footprint; the sentence names the command that starts it), 409 while
the same model is being built. See ``src.services.models.model_export_jobs``.
"""

import asyncio
import hashlib
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile

from src.core.disk_space import DISK_GUARD
from src.core.upload_limits import UploadTooLargeError
from src.db.session import async_session_factory
from src.domain.model_families import PURPOSE_MAX_CHARS
from src.routers.curation._api_error import api_error
from src.schemas.model_admin import ExportRequest
from src.schemas.models import ExportStatus, ExportTaskResponse, ExportTaskStatus
from src.schemas.renamed_fields import renamed_field_message
from src.services.models.model_export import (
    MIN_PT_BYTES,
    SOURCE_SUFFIXES,
    ExportWorkerUnavailableError,
    check_served_name,
    check_source_structure,
    generate_served_name,
    stage_uploaded_file,
    stored_source,
)
from src.services.models.model_export_jobs import (
    ensure_not_building,
    get_export_task,
    list_export_tasks,
    name_is_taken,
    require_export_consumer,
    start_export,
)


router = APIRouter()

# File size limits
MAX_FILE_SIZE_MB = 500
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

_REFUSED: dict[int | str, dict[str, Any]] = {
    409: {
        'description': 'An export of this model name is already active, the name belongs to a '
        'model no upload created'
    },
    503: {'description': 'The model-export worker service is not running'},
}


async def _require_worker() -> None:
    try:
        await require_export_consumer()
    except ExportWorkerUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _started(job_id: uuid.UUID, params: dict[str, Any], created_at: datetime) -> ExportTaskResponse:
    return ExportTaskResponse(
        task_id=str(job_id),
        model_name=params['model_name'],
        served_name=params['served_name'],
        status=ExportStatus.PENDING,
        message='Export started',
        created_at=created_at,
    )


# =============================================================================
# Upload Endpoint
# =============================================================================


async def _refuse_renamed_form_fields(request: Request) -> None:
    """422 for a form field under its old name: FastAPI would drop it and name the model itself."""
    if message := renamed_field_message((await request.form()).keys()):
        raise HTTPException(status_code=422, detail=message)


@router.post(
    '/upload',
    dependencies=[DISK_GUARD, Depends(_refuse_renamed_form_fields)],
    response_model=ExportTaskResponse,
    responses=_REFUSED,
)
async def upload_model(
    file: UploadFile = File(
        ..., description='YOLO detection model: a .pt checkpoint or an .onnx export'
    ),
    # A default although the upload needs one: FastAPI reads an empty form value as a missing field, and
    # both are to be answered ``purpose_invalid`` by the handler.
    purpose: str = Form(
        default='',
        description=f'Required: what the model is for, in 1 to {PURPOSE_MAX_CHARS} characters',
    ),
    served_name: str | None = Form(default=None, description='Custom model name'),
    max_batch: int = Form(default=32, ge=1, le=128, description='Max batch size'),
    auto_load: bool = Form(default=True),
) -> ExportTaskResponse:
    """
    Upload a YOLO detection model and have the frame engine serve it.

    The conversion runs in the model-export worker. Use /models/export/{task_id} to check status.
    Answers 503 when that worker service is not running and 409 while this model is being
    converted or when the name belongs to a model no upload created. A ``purpose`` that is empty,
    too long or holds a NUL is 422 ``purpose_invalid``. The form has no field for the task: the job reads it
    from the model's head and refuses one this release does not serve (``task_not_served``).

    **File Requirements:**
    - A .pt file (Ultralytics checkpoint) or an .onnx file (an Ultralytics export)
    - Maximum size: 500MB
    - A YOLO detection model (segmentation, pose, classification are refused)

    **Export Process:**
    1. The file's structure is checked (a .pt is a zip archive with one data.pkl)
    2. It is kept beside its final path in pytorch_models/
    3. A model_export job is started for the model-export worker
    4. The job loads a .pt in the restricted mode and converts the weights to the engine's own
       format, checked against the source model on two public photos; a model that fails either is
       refused and leaves nothing behind (the earlier weights of that name stay)
    5. The verified weights, `config.pbtxt` and `labels.txt` are placed in the model repository
       as a new version, and the worker loads the model into the engine (if auto_load=True)

    Returns task_id for status polling.
    """
    purpose = purpose.strip()
    # PostgreSQL text holds no NUL, so one is refused here and not by the database
    if not 0 < len(purpose) <= PURPOSE_MAX_CHARS or '\x00' in purpose:
        raise api_error(
            422,
            'purpose_invalid',
            f'say what the model is for, in 1 to {PURPOSE_MAX_CHARS} characters',
        )

    # Validate file extension
    suffix = Path(file.filename).suffix.lower() if file.filename else ''
    if suffix not in SOURCE_SUFFIXES:
        raise HTTPException(status_code=400, detail='File must be a .pt or an .onnx model file')

    # The multipart parser has counted the bytes while spooling the body (``UploadFile.size``), so a file
    # over the cap is refused before any of it is read into this process.
    if file.size is not None and file.size > MAX_FILE_SIZE_BYTES:
        raise UploadTooLargeError(cap_mb=MAX_FILE_SIZE_MB)
    content = await file.read()

    # The counted size is the parser's word; the body is held to the same cap.
    if len(content) > MAX_FILE_SIZE_BYTES:
        raise UploadTooLargeError(cap_mb=MAX_FILE_SIZE_MB)

    if len(content) < MIN_PT_BYTES:
        raise HTTPException(status_code=400, detail='File too small to be a valid model')

    # Before anything is saved or queued: nothing would ever run the job.
    await _require_worker()

    try:
        name = generate_served_name(file.filename or '', served_name)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    async with async_session_factory()() as session:
        # Before the weights are replaced: a running conversion of this name is reading them.
        await ensure_not_building(session, name)
        # A shipped or promoted model shares the repository's namespace; an upload must not become
        # the version the engine serves in its place.
        if await name_is_taken(session, name):
            raise HTTPException(
                status_code=409,
                detail=f'{name!r} is a model in the repository that no upload created; use another name',
            )

    try:
        staged = await stage_uploaded_file(content, name, suffix)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    try:
        digest = await asyncio.to_thread(hashlib.sha256, content)
        started = await start_export(
            served_name=name,
            source_file=staged.final_path,
            max_batch=max_batch,
            auto_load=auto_load,
            new_version=True,
            staged=staged,
            purpose=purpose,
            source_sha256=digest.hexdigest(),
        )
    except BaseException:
        staged.discard()
        raise
    return _started(started.job.id, started.job.params, started.job.created_at)


# =============================================================================
# Export Endpoints
# =============================================================================


@router.post('/{model_name}/export', response_model=ExportTaskResponse, responses=_REFUSED)
async def export_model(
    model_name: str,
    request: ExportRequest,
) -> ExportTaskResponse:
    """
    Convert an uploaded model again and place the result as a new version.

    The model's weights must already be stored in pytorch_models/ (from /upload). Use this
    endpoint to re-export with a different `max_batch`.

    Every detection family is served as one output, `output0 [300, 6]`: `x1, y1, x2, y2, score,
    class` per row, in letterboxed input pixels.

    The conversion runs in the model-export worker (503 when it is not running). Returns task_id
    for status polling.
    """
    try:
        check_served_name(model_name)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    await _require_worker()

    source = stored_source(model_name)
    if source is None:
        raise HTTPException(
            status_code=404,
            detail=f'Model {model_name} not found. Upload it first via POST /models/upload',
        )

    structure_error = check_source_structure(source)
    if structure_error is not None:
        raise HTTPException(status_code=400, detail=structure_error)

    started = await start_export(
        served_name=model_name,
        source_file=source,
        max_batch=request.max_batch,
        auto_load=request.auto_load,
        new_version=False,
    )
    return _started(started.job.id, started.job.params, started.job.created_at)


@router.get('/export/{task_id}', response_model=ExportTaskStatus)
async def get_export_status(task_id: str) -> ExportTaskStatus:
    """Get detailed status of an export task."""
    task = await get_export_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f'Export task {task_id} not found')
    return task


@router.get('/exports', response_model=list[ExportTaskStatus])
async def list_exports() -> list[ExportTaskStatus]:
    """List all export tasks."""
    return await list_export_tasks()
