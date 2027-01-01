"""
Model lifecycle routes: status, load, unload, delete and list.

- GET /models/{name}/status - Get model status (export/load state)
- POST /models/{name}/load - Load model into the frame engine
- POST /models/{name}/unload - Unload model from the frame engine
- DELETE /models/{name} - Delete model files
- GET /models - List all available models
"""

import logging
import shutil
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query

from src.routers.curation._api_error import api_error
from src.schemas.model_admin import ModelStatusResponse
from src.schemas.models import (
    ExportStatus,
    ModelDeleteResponse,
    ModelInfo,
    ModelListResponse,
    ModelLoadResponse,
)
from src.services.engine_inference import forget_detector_size
from src.services.jobs.stop import stop_active_job
from src.services.models.model_control import ModelControlService
from src.services.models.model_export import PYTORCH_MODELS_DIR, SOURCE_SUFFIXES, stored_source
from src.services.models.model_export_jobs import KIND as EXPORT_KIND, list_export_tasks
from src.services.models.model_repository import (
    checked_model_name,
    inside_repository,
    promoted_owner,
    resolve_load_dir,
    resolve_model_dirs,
)
from src.services.models.model_unload_guard import UnloadRefusedError, check_unload
from src.services.training.unload_marker import set_explicitly_unloaded


logger = logging.getLogger(__name__)

_FINISHED = (ExportStatus.COMPLETED, ExportStatus.FAILED, ExportStatus.CANCELLED)

router = APIRouter()

ENGINE_MODELS_DIR = Path('/app/models')


def _valid_name(model_name: str) -> str:
    try:
        return checked_model_name(model_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# =============================================================================
# Model Status Endpoint
# =============================================================================


@router.get('/{model_name}/status', response_model=ModelStatusResponse)
async def get_model_status(model_name: str) -> ModelStatusResponse:
    """
    Get comprehensive status of a model.

    Returns information about:
    - the stored weights file (.pt or .onnx)
    - whether the frame engine's repository holds the model, and its state
    - Current export status (if exporting)
    - Model metadata (classes, file size)
    """
    _valid_name(model_name)
    source = stored_source(model_name)
    has_pytorch = source is not None
    file_size_mb = None
    num_classes = None
    served_dir = resolve_load_dir(ENGINE_MODELS_DIR, model_name)

    if source is not None:
        file_size_mb = round(source.stat().st_size / (1024 * 1024), 2)
    if served_dir is not None:
        labels_file = served_dir / 'labels.txt'
        if labels_file.exists():
            num_classes = len(labels_file.read_text().strip().split('\n'))

    engine = ModelControlService()
    models = await engine.get_repository_index()

    served = False
    engine_state = None
    for m in models:
        if served_dir is not None and m.get('name') == served_dir.name:
            served = True
            engine_state = m.get('state', 'UNKNOWN')
            break

    # Check for active export task
    export_status = None
    export_task_id = None
    for task in await list_export_tasks():
        if task.served_name == model_name and task.status not in _FINISHED:
            export_status = task.status
            export_task_id = task.task_id
            break

    return ModelStatusResponse(
        name=model_name,
        exists=has_pytorch or served,
        pytorch_model=has_pytorch,
        served=served,
        frame_engine_status=engine_state,
        export_status=export_status,
        export_task_id=export_task_id,
        num_classes=num_classes,
        file_size_mb=file_size_mb,
    )


# =============================================================================
# Load/Unload Endpoints
# =============================================================================


@router.post('/{model_name}/load', response_model=ModelLoadResponse)
async def load_model(model_name: str) -> ModelLoadResponse:
    """
    Load a model into the frame engine.

    The model must exist in the model repository (models/ directory).
    Use this to load a model that was previously unloaded or just exported.

    **Note:** A name loads its own folder in the repository; a bare name with no folder of its
    own loads the shipped detector `{name}_trt_end2end`, else `{name}_trt`.
    """
    _valid_name(model_name)
    model_dir = resolve_load_dir(ENGINE_MODELS_DIR, model_name)
    if model_dir is None:
        raise HTTPException(
            status_code=404,
            detail=f'Model {model_name} not found in model repository',
        )
    model_name = model_dir.name

    frame_engine = ModelControlService()
    success, message = await frame_engine.load_model(model_name, for_person=True)

    if not success:
        frame_engine.raise_sign_in_refusal()
        raise HTTPException(status_code=500, detail=message)
    set_explicitly_unloaded(model_dir, False)
    forget_detector_size(model_name)

    return ModelLoadResponse(model_name=model_name, action='load', success=True, message=message)


@router.post('/{model_name}/unload', response_model=ModelLoadResponse)
async def unload_model(
    model_name: str,
    force: bool = Query(False, description='Also unload a core pipeline model'),
) -> ModelLoadResponse:
    """
    Unload a model from the frame engine (files stay in the repository, reloadable).

    Same guard as the delete routes: 403 for the configured detector / OCR
    (even with ``force``), 409 for core models without ``force``.
    """
    _valid_name(model_name)
    try:
        await check_unload(model_name, force=force)
    except UnloadRefusedError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    frame_engine = ModelControlService()
    success, message = await frame_engine.unload_model(model_name)

    if not success:
        frame_engine.raise_sign_in_refusal()
        raise HTTPException(status_code=500, detail=message)
    set_explicitly_unloaded(ENGINE_MODELS_DIR / model_name, True)
    forget_detector_size(model_name)

    return ModelLoadResponse(model_name=model_name, action='unload', success=True, message=message)


# =============================================================================
# Delete Endpoint
# =============================================================================


@router.delete('/{model_name}', response_model=ModelDeleteResponse)
async def delete_model(
    model_name: str,
    force: bool = Query(False, description='Also delete a core pipeline model'),
) -> ModelDeleteResponse:
    """
    Delete a model from the repository and unload it from the frame engine.

    Removes:
    - the stored weights (pytorch_models/{name}.pt or .onnx)
    - the directory named ``name`` and the export family it expands to
      (``_trt``, ``_trt_end2end``, the ONNX intermediate ``_end2end``)

    Also unloads it from the engine, through the shared unload guard first (403
    detector / OCR, 409 core without ``force``); nothing is deleted when any is
    refused. A project-promoted model is a 409 ``project_owned_model``, and one the engine loads at
    start (``OP_MODEL_PRELOAD``) a 409 ``model_in_start_list``, also with ``force``.

    An export of the model that is queued or running is canceled first, and nothing is deleted
    until it has ended (409 ``job_busy`` when it is still stopping after a minute).
    """
    _valid_name(model_name)
    frame_engine = ModelControlService()
    deleted_files, unloaded = [], False
    model_dirs = resolve_model_dirs(ENGINE_MODELS_DIR, model_name)
    for model_dir in model_dirs:
        owner = await promoted_owner(model_dir.name)
        if owner is not None:
            raise api_error(
                409,
                'project_owned_model',
                f'{model_dir.name!r} was promoted by project {owner!r}; delete it with '
                f'DELETE /curation/projects/{owner}/models/{model_dir.name}, which carries '
                'the in-use and sharing guards.',
                owner_project=owner,
            )
    try:
        for model_dir in model_dirs:
            await check_unload(model_dir.name, force=force, deleting=True)
    except UnloadRefusedError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.body) from exc

    export_stopped = False
    for scope in sorted({model_name, *(model_dir.name for model_dir in model_dirs)}):
        export_stopped |= await stop_active_job(
            EXPORT_KIND, scope, None, requested_by='model_delete'
        )
    if export_stopped:  # the stopped export took back what it had placed
        model_dirs = resolve_model_dirs(ENGINE_MODELS_DIR, model_name)

    # Unload from the frame engine first: a refused sign-in deletes nothing
    for model_dir in model_dirs:
        success, _ = await frame_engine.unload_model(model_dir.name)
        if success:
            unloaded = True
        else:
            frame_engine.raise_sign_in_refusal()

    # Delete the stored weights
    for suffix in SOURCE_SUFFIXES:
        pt_file = PYTORCH_MODELS_DIR / f'{model_name}{suffix}'
        if pt_file.exists() and inside_repository(PYTORCH_MODELS_DIR, pt_file):
            pt_file.unlink()
            deleted_files.append(f'pytorch_models/{model_name}{suffix}')
            logger.info(f'Deleted stored weights: {pt_file}')

    for model_dir in model_dirs:
        # Collect files for response
        deleted_files.extend(
            str(f.relative_to(ENGINE_MODELS_DIR.parent))
            for f in model_dir.rglob('*')
            if f.is_file()
        )

        # Delete directory
        shutil.rmtree(model_dir)
        logger.info(f'Deleted model directory: {model_dir}')

    if not deleted_files and not export_stopped:
        raise HTTPException(status_code=404, detail=f'Model {model_name} not found')

    return ModelDeleteResponse(
        model_name=model_name,
        deleted_files=deleted_files,
        unloaded_from_frame_engine=unloaded,
        message=f'Model {model_name} deleted successfully'
        + (', and its export was stopped' if export_stopped else ''),
    )


# =============================================================================
# List Models Endpoint
# =============================================================================


@router.get('/', response_model=ModelListResponse)
async def list_models() -> ModelListResponse:
    """
    List all models in the frame engine's repository.

    Returns all models including:
    - Pre-configured models (yolov11_small, etc.)
    - Custom uploaded models
    - Model status (READY, LOADING, UNAVAILABLE)
    - Available versions
    - Class count (if labels.txt exists)
    """
    frame_engine = ModelControlService()
    ready = await frame_engine.server_ready()
    models = await frame_engine.get_repository_index()

    model_list = []
    for m in models:
        name = m.get('name', '')
        state = m.get('state', 'UNKNOWN')

        labels_path = ENGINE_MODELS_DIR / name / 'labels.txt'
        has_labels = labels_path.exists()
        num_classes = None
        if has_labels:
            num_classes = len(labels_path.read_text().strip().split('\n'))

        # Get config info if available
        config = await frame_engine.get_model_config(name)
        backend = None
        max_batch_size = None
        input_shape = None

        if config:
            backend = config.get('backend') or config.get('platform', '').replace('_plan', '')
            max_batch_size = config.get('max_batch_size')
            if config.get('input'):
                input_config = config['input'][0]
                if 'dims' in input_config:
                    input_shape = input_config['dims']

        model_list.append(
            ModelInfo(
                name=name,
                status=state,
                versions=m.get('versions', []),
                has_labels=has_labels,
                num_classes=num_classes,
                backend=backend,
                max_batch_size=max_batch_size,
                input_shape=input_shape,
            )
        )

    return ModelListResponse(
        models=model_list,
        total=len(model_list),
        frame_engine_status='READY' if ready else 'UNAVAILABLE',
    )
