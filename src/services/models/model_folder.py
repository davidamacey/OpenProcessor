"""The files of one model in the repository the frame engine serves, and how a version is placed.

``models/<name>/<version>/`` holds ``model.safetensors`` and ``model.json`` (the converter's output,
``export/weights/common.py``); ``models/<name>/`` holds the model-level files (``config.pbtxt``,
``labels.txt``, ``class_remap.json``) the engine and the routes read. The promote of a trained run
(``src/services/training/model_promote.py``) and the export of an uploaded model
(``src/services/models/native_export.py``) both place a converted folder as a new version through
this module, so a half-written version is never one the engine can load.
"""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

#: The model-level files a placement rewrites; a failed one puts the served version's back.
MODEL_LEVEL_FILES = ('config.pbtxt', 'labels.txt', 'class_remap.json')
#: The files of a converted model: the manifest the engine reads first and the weights it names.
MANIFEST_FILE = 'model.json'
WEIGHTS_FILE = 'model.safetensors'


def existing_versions(model_dir: Path) -> list[int]:
    """The numbered version folders under ``model_dir``, ascending.

    The repository numbers its version folders as plain integers (``1``, ``2``, ...); anything else
    (``config.pbtxt``, a dotted staging folder) is ignored. An empty list means no version has ever
    been placed here, even if the folder exists.
    """
    if not model_dir.is_dir():
        return []
    return sorted(
        int(entry.name) for entry in model_dir.iterdir() if entry.is_dir() and entry.name.isdigit()
    )


def next_version(model_dir: Path) -> int:
    """The version a placement adds: the engine serves the highest number, so a new one is added
    beside the served one and never overwrites it."""
    versions = existing_versions(model_dir)
    return (max(versions) + 1) if versions else 1


def is_native_model(folder: Path) -> bool:
    return all((folder / name).is_file() for name in (MANIFEST_FILE, WEIGHTS_FILE))


def read_model_level_files(model_dir: Path) -> dict[str, bytes]:
    """The model-level files as they are before a placement rewrites them."""
    return {
        name: (model_dir / name).read_bytes()
        for name in MODEL_LEVEL_FILES
        if (model_dir / name).is_file()
    }


def place_native(built: Path, version_dir: Path) -> None:
    """Make ``version_dir`` hold the converted model; the directory appears complete.

    Each file is copied under a dotted name and renamed, the manifest last: the engine loads the
    latest numbered version and reads ``model.json`` first, so a half-written version is never one.
    """
    version_dir.mkdir(parents=True, exist_ok=False)
    try:
        for name in (WEIGHTS_FILE, MANIFEST_FILE):
            staging = version_dir / f'.{name}.partial'
            shutil.copyfile(built / name, staging)
            staging.replace(version_dir / name)
    except BaseException:
        shutil.rmtree(version_dir, ignore_errors=True)
        raise


def roll_back(
    model_dir: Path, version_dir: Path, saved: Mapping[str, bytes], *, keep_folder: bool
) -> None:
    """Undo a placement that put ``version_dir`` in place but did not complete.

    With an earlier served version (``keep_folder``) only the new version goes and the model-level
    files return to what they were. Without one the whole folder goes: a folder holding a config and
    no version is a model the engine lists but cannot serve.
    """
    if not keep_folder:
        shutil.rmtree(model_dir, ignore_errors=True)
        return
    shutil.rmtree(version_dir, ignore_errors=True)
    for name in MODEL_LEVEL_FILES:
        path = model_dir / name
        if name in saved:
            path.write_bytes(saved[name])
        else:
            path.unlink(missing_ok=True)
