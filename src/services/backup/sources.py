"""The paths one backup run copies, from a target's includes (chapter 11, ``INTERFACE.md`` section 4).

The database is always copied and is not a path; this module lists the files. Everything a person decided and
everything that costs GPU time to make again is copied when its include is on; thumbnails, crops and previews
(made again on a miss), the secrets folder and monitoring history never are. The plan also carries the served
sentences of what is left out (the same ones the target's overview shows), so the manifest of a run says what its
copy does not hold.

Folders go to restic as folders; the promoted models and the install files go as a list of files, because a
model folder holds built engines (``*.plan``) that are made again from the ONNX file and must not be copied.
A folder or source a target names is a promise: one that is not there stops the run (``SourcesError``) instead of
being skipped; the folders that appear only once there is something to keep (``training_runs``, a project's
``originals``) are listed when they exist. A bucket store is never read here: its protection is the bucket's own.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

from src.config.curation_accessors import get_curation_config
from src.config.env import env_path
from src.config.storage import store_is_bucket, store_local_dir
from src.domain import backup_words as words


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from src.db.repos.backup_targets import TargetRow

INSTALL_DIR: Final = Path('/install')
"""Where the backup worker mounts the settings file and the compose file (read-only)."""
MAX_LISTED_FILES: Final = 50_000
"""The most files listed for the models and install files of one run: a bound, not a limit anyone meets."""
READABLE_FOLDER: Final = 'readable'
"""The readable tree of uploaded originals, a folder of the store beside ``projects/`` (``storage_tree.py``): copied
when the library keeps one, absent when it does not."""
STATE_FOLDERS: Final = ('projects', 'training_runs')
"""The state volume's folders a run copies whole (the restore puts them back the same way)."""
_INSTALL_NAMES: Final = ('.env', 'managed.env')
"""``managed.env`` is the installer's ``.install/managed.env`` (the values it computed and the options a person gave it),
mounted flat beside ``.env``."""


class SourcesError(RuntimeError):
    """A path the target names cannot be read from this worker: the run ends ``source_unreadable``."""


@dataclass(frozen=True)
class SourceEnv:
    """Where things are on this worker, and the two facts that come from the database."""

    store_dir: Path | None
    bucket: bool
    state_dir: Path
    models_dir: Path
    install_dir: Path
    promoted_models: tuple[str, ...]
    folder_sources: Mapping[str, Path]
    """Source id to the folder it reads, for the folder sources among those a target names."""


@dataclass(frozen=True)
class SourcePlan:
    folders: tuple[Path, ...]
    files: tuple[Path, ...]
    not_included: tuple[str, ...]


def source_env(
    promoted_models: Sequence[str],
    folder_sources: Mapping[str, Path],
    *,
    bucket: bool | None = None,
) -> SourceEnv:
    """The environment of this worker: the store, the state volume, the models folder and the install mount."""
    return SourceEnv(
        store_dir=store_local_dir(),
        bucket=store_is_bucket() if bucket is None else bucket,
        state_dir=get_curation_config().state_dir,
        models_dir=env_path('OP_MODEL_REPO', '/app/models'),
        install_dir=INSTALL_DIR,
        promoted_models=tuple(promoted_models),
        folder_sources=dict(folder_sources),
    )


def _existing(*paths: Path) -> list[Path]:
    return [p for p in paths if p.is_dir()]


def _originals(env: SourceEnv) -> list[Path]:
    store = env.store_dir
    if store is None or not store.is_dir():
        raise SourcesError(
            'the store folder is not mounted here, so the originals cannot be copied'
        )
    per_project = sorted(p for p in (store / 'projects').glob('*/originals') if p.is_dir())
    return [*per_project, *_existing(store / READABLE_FOLDER)]


def _files_below(folder: Path, budget: int) -> list[Path]:
    found: list[Path] = []
    for root, _dirs, names in os.walk(folder):
        for name in sorted(names):
            if not name.endswith('.plan'):
                found.append(Path(root) / name)
                if len(found) > budget:
                    raise SourcesError(f'more than {MAX_LISTED_FILES} files to copy below {folder}')
    return found


def _model_files(env: SourceEnv) -> list[Path]:
    found: list[Path] = []
    for name in env.promoted_models:
        if not name or name in {'.', '..'} or '/' in name or '\\' in name or '\0' in name:
            raise SourcesError(f'a promoted model name that leaves the models folder: {name!r}')
        folder = env.models_dir / name
        if folder.is_dir():
            found.extend(_files_below(folder, MAX_LISTED_FILES - len(found)))
    return found


def _install_files(env: SourceEnv) -> list[Path]:
    if not env.install_dir.is_dir():
        raise SourcesError(
            'the install folder is not mounted here, so its settings cannot be copied'
        )
    names = {*_INSTALL_NAMES, *(p.name for p in env.install_dir.glob('docker-compose*.y*ml'))}
    return sorted(env.install_dir / n for n in names if (env.install_dir / n).is_file())


def _named_folders(target: TargetRow, env: SourceEnv) -> list[Path]:
    folders = []
    for source_id in target.include_sources:
        folder = env.folder_sources.get(source_id)
        if folder is None or not folder.is_dir():
            raise SourcesError(
                f'the photo folder of source {source_id} is not a folder this worker reads'
            )
        folders.append(folder)
    return folders


def plan_sources(target: TargetRow, env: SourceEnv) -> SourcePlan:
    """What a run of ``target`` copies, and the sentences of what it leaves out.

    Raises:
        SourcesError: a store, folder, source or install folder the target asks for is not there, a model name
            leaves the models folder, or a list is longer than ``MAX_LISTED_FILES``.
    """
    folders: list[Path] = []
    files: list[Path] = []
    if target.include_originals and not env.bucket:
        folders += _originals(env)
    if target.include_state_files:
        folders += _existing(*(env.state_dir / name for name in STATE_FOLDERS))
    folders += _named_folders(target, env)
    if target.include_promoted_models:
        files += _model_files(env)
    if target.include_install_files:
        files += _install_files(env)
    left_out = words.not_included(
        originals=target.include_originals,
        bucket=env.bucket,
        state_files=target.include_state_files,
        promoted_models=target.include_promoted_models,
        install_files=target.include_install_files,
        sources=len(target.include_sources),
    )
    return SourcePlan(tuple(folders), tuple(files), tuple(left_out))
