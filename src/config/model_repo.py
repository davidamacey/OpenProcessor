"""Where the model repository is mounted in this container (``OP_TRITON_MODEL_REPO``)."""

from __future__ import annotations

from pathlib import Path
from typing import Final

from src.config.env import env_path


DEFAULT_MODEL_REPO: Final = Path('/app/models')


def model_repo_dir() -> Path:
    """``OP_TRITON_MODEL_REPO``, else ``/app/models``; read at call time so a test or a deployment
    overlay that mounts the repository elsewhere is honoured."""
    return env_path('OP_TRITON_MODEL_REPO', DEFAULT_MODEL_REPO)
