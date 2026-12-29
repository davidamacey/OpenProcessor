"""Whether the model of a stage that loads on first use is installed: a version folder of the model repository that
holds the manifest and the weights the engine serves. These are the stages ``pose`` (``OP_POSE_MODEL``), ``obb``
(``OP_OBB_MODEL``) and ``classify`` (``ServedModels.CLASSIFY_MODEL``). ``obb`` and ``classify`` also need their
label names: a class number is never used as a name.

The stage of a project's choice needs it. A stored choice that names the stage while the model is not installed is
refused at ingest (409 ``processing_invalid`` with the reason ``model_missing``), never run without it.
"""

from __future__ import annotations

import asyncio
from typing import Literal

from src.config.model_repo import model_repo_dir
from src.config.settings import ServedModels
from src.domain.stage_choice import ChoiceError
from src.services.curation.processing_store import refused
from src.services.models.model_folder import existing_versions, is_native_model
from src.services.models.model_repository import checked_model_name, resolve_load_dir
from src.utils.class_names import get_class_names


ModelStage = Literal['pose', 'obb', 'classify']


def _model_of(stage: ModelStage) -> str:
    return {
        'pose': ServedModels.POSE_MODEL,
        'obb': ServedModels.OBB_MODEL,
        'classify': ServedModels.CLASSIFY_MODEL,
    }[stage]


def _installed(stage: ModelStage) -> bool:
    model = _model_of(stage)
    try:
        name = checked_model_name(model)
    except ValueError:
        return False
    directory = resolve_load_dir(model_repo_dir(), name)
    if directory is None:
        return False
    versions = existing_versions(directory)
    if not versions or not is_native_model(directory / str(max(versions))):
        return False
    return bool(get_class_names(name))  # a model with no labels names nothing


async def stage_model_installed(stage: ModelStage) -> bool:
    """Whether the latest version of the stage's model is in the repository, read off the event loop."""
    return await asyncio.to_thread(_installed, stage)


async def stage_model_labels(stage: ModelStage) -> list[str]:
    """The names the stage's model gives its classes (none when it has no label file), read off the event loop."""
    names = await asyncio.to_thread(get_class_names, _model_of(stage))
    return list(names.values())


async def require_stage_model(stage: ModelStage, status: int = 409) -> None:
    """Refuse a choice that runs ``stage`` while its model is not installed.

    Raises:
        RequestRejectedError: ``processing_invalid`` with the reason ``model_missing`` and the stage.
    """
    if not await stage_model_installed(stage):
        raise refused(ChoiceError('model_missing', stage), status)


__all__ = ['ModelStage', 'require_stage_model', 'stage_model_installed', 'stage_model_labels']
