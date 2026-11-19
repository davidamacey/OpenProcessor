"""Physical directories of the named storage roots (02c section 5), from the existing settings.

No new variable: each root reads where today's code reads it. The ``projects`` root holds
``<slug>/...`` under ``OP_PROJECTS_DATA_ROOT``; the ``staging`` root holds the client images a queued VLM batch reads (``<state>/staging``);
``upgrade`` lives under ``OP_STATE_DIR``. ``bakeoff_results`` is the per-project
bake-off results directory where it already is (``<state>/projects/<slug>/bakeoff_jobs/out``): key
``bakeoff_results/<slug>/<job_id>``. Uploaded models keep the key ``models/pytorch_models/<file>``;
that sub-folder is the separate ``pytorch_models`` mount, not a folder of the models root.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from src.config.curation_accessors import get_curation_config
from src.config.env import EnvError, env_optional_str, env_path
from src.config.projects import projects_data_root


if TYPE_CHECKING:
    from collections.abc import Mapping

    from src.config.curation import CurationConfig


PYTORCH_MODELS_DIR = Path('/app/pytorch_models')
# The name the key of a photo under ``cfg.source_root`` carries, and the one for the project folders
# of the state directory (dataset copies): ``source/<name>/<relative path>``.
SOURCE_ROOT_NAME = 'source_root'
PROJECT_STATE_ROOT = 'project_state'
STORAGE_URL_VAR = 'OP_STORAGE_URL'


@dataclass(frozen=True)
class StorageRootPaths:
    # Root name to folder: the ``source/<root name>/...`` keys of photos read in place.
    source_roots: Mapping[str, Path]
    projects: Path
    models: Path
    staging: Path
    upgrade: Path
    bakeoff_results: Path
    pytorch_models: Path
    # The directory of the Rust durable store (``OP_STORAGE_URL``), None when it has none.
    store: Path | None = None


def storage_root_paths() -> StorageRootPaths:
    cfg = get_curation_config()
    return StorageRootPaths(
        source_roots=source_root_folders(cfg),
        projects=projects_data_root(),
        models=env_path('OP_TRITON_MODEL_REPO', '/app/models'),
        staging=staging_dir(cfg),
        upgrade=cfg.state_dir / 'upgrade',
        bakeoff_results=cfg.state_dir / 'projects',
        pytorch_models=PYTORCH_MODELS_DIR,
        store=store_local_dir(),
    )


def source_root_folders(cfg: CurationConfig) -> dict[str, Path]:
    """Root name to folder for the ``source`` keys: each ``source_path_aliases`` name, ``source_root``
    and ``project_state`` (``<state dir>/projects``, where dataset copies live)."""
    return {
        **cfg.source_path_aliases,
        SOURCE_ROOT_NAME: cfg.source_root,
        PROJECT_STATE_ROOT: cfg.state_dir / 'projects',
    }


def staging_dir(cfg: CurationConfig) -> Path:
    """Where the images of queued VLM batches wait for their job: one directory for the deployment."""
    return cfg.state_dir / 'staging'


def store_local_dir() -> Path | None:
    """The directory of a ``file://`` ``OP_STORAGE_URL``; ``None`` when it is unset or an ``s3://`` URL.

    Raises :class:`EnvError` naming the variable for any other value, as the Rust side refuses it.
    """
    url = env_optional_str(STORAGE_URL_VAR)
    if url is None or url.startswith('s3://'):
        return None
    if not url.startswith('file://'):
        raise EnvError(STORAGE_URL_VAR, url, 'expected file:///absolute/dir or s3://bucket')
    directory = url.removeprefix('file://')
    if not directory.startswith('/'):
        raise EnvError(STORAGE_URL_VAR, url, 'a file:// URL needs an absolute path')
    return Path(directory)


def require_storage_url() -> None:
    """Stop a process that reads kept photos when ``OP_STORAGE_URL`` is missing or malformed.

    :func:`store_local_dir` answers ``None`` for an unset variable (a process that never touches the
    store may run without it); a process that does must name it at its start.
    """
    if env_optional_str(STORAGE_URL_VAR) is None:
        raise EnvError(STORAGE_URL_VAR, '', 'not set: file:///absolute/dir or s3://bucket')
    store_local_dir()


def configured_source_roots(config: CurationConfig | None = None) -> tuple[Path, ...]:
    """Every root a photo's path may sit under: ``source_root``, ``upload_root`` and each
    ``source_path_aliases`` value. The upload root is server-managed, so an uploaded photo's stored
    path passes the same guard as a mounted source folder."""
    cfg = config or get_curation_config()
    return (cfg.source_root, cfg.upload_root, *cfg.source_path_aliases.values())
