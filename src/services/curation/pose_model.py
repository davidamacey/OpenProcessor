"""Whether the pose model (``OP_POSE_MODEL``) is installed: a version folder of the model repository that holds the
manifest and the weights the engine serves.

The stage ``pose`` of a project's choice needs it. A stored choice that names ``pose`` while the model is not
installed is refused at ingest (409 ``processing_invalid`` with the reason ``model_missing``), never run without it.
"""

from __future__ import annotations

import asyncio

from src.config.model_repo import model_repo_dir
from src.config.settings import TritonModelConfig
from src.domain.stage_choice import ChoiceError
from src.services.curation.processing_store import refused
from src.services.models.model_folder import existing_versions, is_native_model
from src.services.models.model_repository import checked_model_name, resolve_load_dir


def _installed() -> bool:
    try:
        name = checked_model_name(TritonModelConfig.POSE_MODEL)
    except ValueError:
        return False
    directory = resolve_load_dir(model_repo_dir(), name)
    if directory is None:
        return False
    versions = existing_versions(directory)
    return bool(versions) and is_native_model(directory / str(max(versions)))


async def pose_installed() -> bool:
    """Whether the latest version of the pose model is in the repository, read off the event loop."""
    return await asyncio.to_thread(_installed)


async def require_pose_model(status: int = 409) -> None:
    """Refuse a choice that runs ``pose`` while the model is not installed.

    Raises:
        RequestRejectedError: ``processing_invalid`` with the reason ``model_missing`` and the stage ``pose``.
    """
    if not await pose_installed():
        raise refused(ChoiceError('model_missing', 'pose'), status)


__all__ = ['pose_installed', 'require_pose_model']
