"""
Model Export Service: the validation and naming rules of an uploaded model.

The API image carries no torch or Ultralytics, so ``POST /models/upload`` and
``POST /models/{name}/export`` do not convert the weights themselves. They check the file's
structure here (``check_source_structure``, standard library) and start a ``model_export`` job
(``src/services/models/model_export_jobs.py``) that the ``gpu_export`` consumer, the export
image's ``export/export_tasks.py``, runs: the restricted load of a ``.pt`` (``validate_pytorch_model``),
then the native conversion that writes the verified weights the frame engine serves
(``src/services/models/native_export.py``). The job row is the task and its status; nothing is
kept in a process or in a file.
"""

import logging
import pickle  # nosec B403 - only names pickle.UnpicklingError, never loads
import re
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config.storage import PYTORCH_MODELS_DIR
from src.domain.model_families import is_original_yolov5


logger = logging.getLogger(__name__)

# What reading an untrusted checkpoint can raise: a damaged archive, a refused or unknown pickle
# class, a missing attribute. Each one rejects the upload with its message.
_UNREADABLE_CHECKPOINT = (
    OSError,
    EOFError,
    RuntimeError,
    ValueError,
    TypeError,
    KeyError,
    AttributeError,
    AssertionError,
    ImportError,
    pickle.UnpicklingError,
    zipfile.BadZipFile,
)


MIN_PT_BYTES = 1000
MAX_PT_BYTES = 500 * 1024 * 1024
_PT_MEMBER = 'data.pkl'
#: The weights an upload may carry: an Ultralytics checkpoint, or the ONNX an Ultralytics export wrote.
SOURCE_SUFFIXES = ('.pt', '.onnx')


def _size_error(file_size: int) -> str | None:
    if file_size < MIN_PT_BYTES:
        return 'File too small to be a valid model'
    if file_size > MAX_PT_BYTES:
        return 'File too large (max 500MB)'
    return None


def check_pt_structure(file_path: Path) -> str | None:
    """
    The route-side check of an uploaded ``.pt``, with the standard library only.

    A file saved by ``torch.save`` is a zip archive with one ``<archive>/data.pkl`` member
    (https://pytorch.org/docs/stable/notes/serialization.html). Nothing is unpickled here: the
    restricted load (``validate_pytorch_model``) runs in the export job.

    Returns:
        ``None`` when the file has the structure, else the reason it was refused.
    """
    size_error = _size_error(file_path.stat().st_size)
    if size_error is not None:
        return size_error
    if not zipfile.is_zipfile(file_path):
        return 'Not a PyTorch checkpoint (not a zip archive)'
    try:
        with zipfile.ZipFile(file_path) as archive:
            members = [name for name in archive.namelist() if name.split('/')[-1] == _PT_MEMBER]
    except zipfile.BadZipFile as e:
        return f'Not a PyTorch checkpoint (damaged zip archive: {e})'
    if len(members) != 1 or members[0].count('/') != 1:
        return f'Not a PyTorch checkpoint (expected exactly one <archive>/{_PT_MEMBER})'
    return None


def check_source_structure(file_path: Path) -> str | None:
    """The route-side check of an uploaded or stored model file, by its extension.

    A ``.pt`` must have the structure of a ``torch.save`` archive (``check_pt_structure``). An
    ``.onnx`` is a protobuf with no signature to test, so only its size is checked here; the
    conversion reads it and refuses anything that is not an Ultralytics detection export.

    Returns:
        ``None`` when the file passes, else the reason it was refused.
    """
    if file_path.suffix == '.onnx':
        return _size_error(file_path.stat().st_size)
    return check_pt_structure(file_path)


def stored_source(model_name: str) -> Path | None:
    """The weights stored for ``model_name`` (``{name}.pt`` or ``{name}.onnx``), or ``None``.

    Falls back to the first ``{name}*`` file of either type, as the export route always did.
    """
    for suffix in SOURCE_SUFFIXES:
        exact = PYTORCH_MODELS_DIR / f'{model_name}{suffix}'
        if exact.exists():
            return exact
    for suffix in SOURCE_SUFFIXES:
        candidates = sorted(PYTORCH_MODELS_DIR.glob(f'{model_name}*{suffix}'))
        if candidates:
            return candidates[0]
    return None


def _validate_original_yolov5(file_path: Path) -> tuple[bool, str, dict[str, Any]]:
    """An original ``ultralytics/yolov5`` checkpoint, read by the converter's own restricted loader.

    ``weights.yolov5_pt`` unpickles it with ``torch.load(weights_only=True)`` and a list of safe classes, so
    nothing of that repository runs; a class outside the list refuses the file by name. The export image has
    the ``weights`` package, the API image does not: only the export job calls this.
    """
    from weights import yolov5_pt
    from weights.common import ConversionError

    try:
        model, _ = yolov5_pt.load_checkpoint(file_path)
        names = yolov5_pt.class_names(model)
    except ConversionError as exc:
        return False, f'Original YOLOv5 checkpoint refused: {exc}', {}
    info = {
        'task': 'detect',
        'num_classes': len(names),
        'class_names': names,
        'architecture': yolov5_pt.FAMILY,
    }
    return True, 'Valid YOLO detection model (original YOLOv5)', info


def _architecture_of(model: Any) -> str:
    """The family the checkpoint's yaml names, by the converter's own rule (``weights.yolo_spec.family_of``:
    ``yolo26``, ``yolov8-p6``), or the yaml's file name when it names none; the export image has the
    ``weights`` package, the API image does not, and only the export job calls this."""
    from weights import yolo_spec
    from weights.common import ConversionError

    try:
        return str(yolo_spec.family_of(model))
    except ConversionError:
        return str(getattr(model, 'yaml', {}).get('yaml_file', ''))


def validate_pytorch_model(file_path: Path) -> tuple[bool, str, dict[str, Any]]:
    """
    Validate a ``.pt`` is a YOLO detection model, by the restricted load (runs on ``gpu_export``).

    Imports torch and Ultralytics, which the export image has and the API image does not: only
    the export job calls it.

    Returns:
        Tuple of (is_valid, error_message, model_info)
    """
    try:
        import torch
        from ultralytics.nn.tasks import _SafeLoad, guess_model_task, torch_safe_load

        # torch_safe_load quietly drops safe_only when this torch cannot restrict
        # unpickling; refuse instead of falling back to an unrestricted load.
        if not _SafeLoad.SUPPORTED:
            return False, 'Restricted model loading is unavailable in this build', {}

        size_error = _size_error(file_path.stat().st_size)
        if size_error is not None:
            return False, size_error, {}

        # Restricted load: torch.load(weights_only=True) plus the Ultralytics
        # allow-list of model classes, requested per call (not via the
        # ULTRALYTICS_SAFE_LOAD env var alone). Anything else in the file is refused.
        try:
            ckpt, _ = torch_safe_load(file_path, safe_only=True)
        except TypeError:
            if is_original_yolov5(file_path):
                return _validate_original_yolov5(file_path)
            raise
        model = ckpt.get('model') if isinstance(ckpt, dict) else None
        if model is None or not hasattr(model, 'names'):
            return False, 'Not an Ultralytics model checkpoint', {}
        names = model.names

        model_info = {
            # a saved checkpoint need not record a task: Ultralytics takes model.args['task']
            # first, then the yaml, then the head modules
            'task': guess_model_task(model) or 'detect',
            'num_classes': len(names),
            'class_names': list(names.values()) if isinstance(names, dict) else [],
            'ultralytics_version': ckpt.get('version'),
            'architecture': _architecture_of(model),
        }

        if model_info['task'] != 'detect':
            return False, f'Only detection models supported, got: {model_info["task"]}', model_info

        del model
        torch.cuda.empty_cache()

        return True, 'Valid YOLO detection model', model_info

    except _UNREADABLE_CHECKPOINT as e:
        return False, f'Validation error: {e}', {}


TRITON_NAME_RE = re.compile(r'^[a-z0-9][a-z0-9_]{0,63}$')
"""The name becomes a file under pytorch_models/, a model directory and the worker's
``pt:name:batch`` argument, so it is a slug or nothing."""


def check_triton_name(name: str) -> str:
    """Return ``name`` if it is a Triton model slug, else raise ValueError."""
    if not TRITON_NAME_RE.fullmatch(name):
        msg = (
            f'Invalid model name {name!r}: use 1-64 lowercase letters, digits or underscores, '
            'starting with a letter or digit'
        )
        raise ValueError(msg)
    return name


def generate_triton_name(filename: str, custom_name: str | None = None) -> str:
    """Triton model name from ``custom_name`` or the file name, normalised then checked."""
    if custom_name:
        return check_triton_name(custom_name.lower().replace('-', '_').replace(' ', '_'))

    stem = Path(filename).stem.lower().replace('-', '_').replace(' ', '_')

    # Remove common suffixes
    for suffix in ['_best', '_last', '_final']:
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]

    return check_triton_name(stem)


class ExportWorkerUnavailableError(RuntimeError):
    """No model-export worker is running, so a started job would never be picked up."""


@dataclass(frozen=True)
class StagedUpload:
    """A validated upload waiting beside its final path; ``place`` makes it the stored weights."""

    path: Path
    final_path: Path

    def place(self) -> None:
        """Atomic: the weights a running conversion reads are never half-written. The other type's
        file of the same name (a ``.pt`` replaced by an ``.onnx``) goes, so one model has one source."""
        self.path.replace(self.final_path)
        for suffix in SOURCE_SUFFIXES:
            if suffix != self.final_path.suffix:
                self.final_path.with_suffix(suffix).unlink(missing_ok=True)

    def discard(self) -> None:
        self.path.unlink(missing_ok=True)


async def stage_uploaded_file(content: bytes, served_name: str, suffix: str) -> StagedUpload:
    """
    Check an uploaded file's structure and keep it next to its final path without replacing anything.

    ``suffix`` is the file's type (``.pt`` or ``.onnx``). The export job places it once the
    conversion was verified (the job start is what answers 409 for a running export of the same
    name), so a refused upload replaces nothing.

    Raises:
        ValueError: If the structural check fails
    """
    PYTORCH_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if suffix not in SOURCE_SUFFIXES:
        raise ValueError(f'The file must be a .pt or an .onnx model, not {suffix!r}')
    # Same directory as the final path (so ``place`` is a rename); a leading dot keeps it out of
    # the ``{name}*`` lookup of the export route.
    with tempfile.NamedTemporaryFile(
        delete=False, dir=PYTORCH_MODELS_DIR, prefix='.upload-', suffix=suffix
    ) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        error_msg = check_source_structure(tmp_path)
        if error_msg is not None:
            raise ValueError(error_msg)
    except ValueError:
        tmp_path.unlink(missing_ok=True)
        raise
    except Exception as e:
        tmp_path.unlink(missing_ok=True)
        raise ValueError(f'Failed to save file: {e}') from e
    return StagedUpload(tmp_path, PYTORCH_MODELS_DIR / f'{served_name}{suffix}')
