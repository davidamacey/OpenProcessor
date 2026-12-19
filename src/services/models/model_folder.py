"""The files of one model in the repository the frame engine serves, and how a version is placed.

``models/<name>/<version>/`` holds ``model.safetensors`` and ``model.json`` (the converter's output,
``export/weights/common.py``) and, for a model made on this install, the checkpoint they were converted from
(``source.pt`` or ``source.onnx``, the file whose SHA-256 ``model.json`` records): the TensorRT engine of the model
is built from it on the card it runs on (``export/trt/build_engines.py``), as the product's models are built from
their recipes' checkpoints, so it must outlive the training run or the upload it came from. ``models/<name>/`` holds the model-level files (``config.pbtxt``,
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
#: The kept checkpoint of a model made on this install: ``source`` with the checkpoint's own suffix.
SOURCE_STEM = 'source'
SOURCE_SUFFIXES = ('.pt', '.onnx')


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


def kept_source(folder: Path) -> Path | None:
    """The checkpoint kept in ``folder`` (``source.pt`` or ``source.onnx``), or ``None``."""
    for suffix in SOURCE_SUFFIXES:
        path = folder / f'{SOURCE_STEM}{suffix}'
        if path.is_file():
            return path
    return None


def keep_source(checkpoint: Path, built: Path) -> Path:
    """Copy ``checkpoint`` into the converted folder ``built`` as its kept source; the copy.

    Raises:
        ValueError: The checkpoint is neither a ``.pt`` nor an ``.onnx`` file.
    """
    if checkpoint.suffix not in SOURCE_SUFFIXES:
        raise ValueError(f'{checkpoint.name}: a kept source is a .pt or an .onnx file')
    kept = built / f'{SOURCE_STEM}{checkpoint.suffix}'
    shutil.copyfile(checkpoint, kept)
    return kept


def _placed_files(built: Path) -> tuple[str, ...]:
    """The files of ``built`` a placement copies, in order: the kept source, the weights, the manifest last.

    Raises:
        FileNotFoundError: ``built`` keeps no source (:func:`keep_source` was not called): the model's TensorRT
            engine could never be built.
    """
    source = kept_source(built)
    if source is None:
        raise FileNotFoundError(
            f'{built} keeps no {SOURCE_STEM}.pt or {SOURCE_STEM}.onnx: a model made on this install keeps the '
            'checkpoint its weights were converted from'
        )
    return (source.name, WEIGHTS_FILE, MANIFEST_FILE)


def read_model_level_files(model_dir: Path) -> dict[str, bytes]:
    """The model-level files as they are before a placement rewrites them."""
    return {
        name: (model_dir / name).read_bytes()
        for name in MODEL_LEVEL_FILES
        if (model_dir / name).is_file()
    }


def place_native(built: Path, version_dir: Path) -> None:
    """Make ``version_dir`` hold the converted model and its kept source; the directory appears complete.

    Each file is copied under a dotted name and renamed, the manifest last: the engine loads the
    latest numbered version and reads ``model.json`` first, so a half-written version is never one.

    Raises:
        FileNotFoundError: ``built`` keeps no source (nothing is placed).
    """
    names = _placed_files(built)
    version_dir.mkdir(parents=True, exist_ok=False)
    try:
        for name in names:
            staging = version_dir / f'.{name}.partial'
            shutil.copyfile(built / name, staging)
            staging.replace(version_dir / name)
    except BaseException:
        shutil.rmtree(version_dir, ignore_errors=True)
        raise


def place_native_over(built: Path, version_dir: Path) -> None:
    """Add the converted pair to a version folder that exists and holds no converted model.

    The 0.8.0 upgrade of a model a person uploaded or promoted in 0.7.0: its version folder holds
    only the old engine (``model.plan``). The version number stays, so the rows that name it stay
    true, and the old file is not touched. Same order as :func:`place_native` (manifest last); a
    failure removes what this call wrote and nothing else.

    Raises:
        FileNotFoundError: ``version_dir`` is not a folder, or ``built`` keeps no source.
        FileExistsError: ``version_dir`` already holds a converted model.
    """
    names = _placed_files(built)
    if not version_dir.is_dir():
        raise FileNotFoundError(f'{version_dir} is not a model version folder')
    if is_native_model(version_dir):
        raise FileExistsError(f'{version_dir} already holds a converted model')
    written: list[Path] = []
    try:
        for name in names:
            staging = version_dir / f'.{name}.partial'
            written.append(staging)
            shutil.copyfile(built / name, staging)
            final = version_dir / name
            written.append(final)
            staging.replace(final)
    except BaseException:
        for path in written:
            path.unlink(missing_ok=True)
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
