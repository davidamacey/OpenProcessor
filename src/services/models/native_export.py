"""Put the converted model of an upload or an export in the model repository the engine serves.

The export image converts the weights (``export/weights/yolo.py``: verified ``model.safetensors``
and ``model.json``, numerically checked against the source framework) into a scratch folder. This
module is what happens next, with the standard library only so the API image can import it:

1. :func:`read_converted` reads the manifest and refuses a model that is not a verified detector.
2. :func:`install` writes ``config.pbtxt`` and ``labels.txt`` and then places the pair as a new
   version, the manifest last (``src/services/models/model_folder.py``). A failure puts the
   repository back as it was: an earlier version and its model-level files stay, a model with no
   earlier version loses its whole folder.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.domain.fused_detector_config import render_fused_config
from src.domain.job_failure import JobFailedError
from src.services.models import model_folder
from src.services.training.yolo_labels import render_labels_file
from src.utils.atomic_write import atomic_write_bytes


if TYPE_CHECKING:
    from pathlib import Path

REFUSED = 'model_refused'


@dataclass(frozen=True)
class ConvertedModel:
    """What the verified manifest says about a converted detector."""

    architecture: str
    class_names: tuple[str, ...]
    input_size: int


def _refused(folder: Path, why: str) -> JobFailedError:
    return JobFailedError(REFUSED, f'{folder.name}: {why}')


def read_converted(folder: Path) -> ConvertedModel:
    """The facts of the converted model in ``folder``.

    Raises:
        JobFailedError: ``model_refused``: no manifest, a manifest whose numeric verification did
            not pass, a model that is not a detector, or one whose input is not a square image.
    """
    path = folder / model_folder.MANIFEST_FILE
    try:
        manifest: dict[str, Any] = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise _refused(folder, f'the conversion left no readable {path.name}: {exc}') from exc
    if not (manifest.get('verification') or {}).get('passed'):
        raise _refused(folder, 'the converted weights did not pass verification')
    if manifest.get('task') != 'detect':
        raise _refused(folder, f'only detection models are served, got {manifest.get("task")!r}')
    shape = manifest.get('input_shape') or []
    if len(shape) != 3 or shape[1] != shape[2]:
        raise _refused(folder, f'expected a square [3, S, S] input, got {shape!r}')
    names = tuple(str(name) for name in manifest.get('class_names') or ())
    if not names:
        raise _refused(folder, 'the model has no class names')
    return ConvertedModel(str(manifest.get('architecture')), names, int(shape[1]))


def install(
    built: Path,
    model_dir: Path,
    *,
    name: str,
    version: int,
    max_batch: int,
    converted: ConvertedModel,
) -> None:
    """Write the model-level files, then place ``built`` as ``model_dir/<version>``.

    The engine loads a version only once its manifest exists, and the manifest is the last file
    placed, so a model is never half there. Any failure rolls the repository back.
    """
    saved = model_folder.read_model_level_files(model_dir)
    keep_folder = bool(model_folder.existing_versions(model_dir))
    version_dir = model_dir / str(version)
    try:
        model_dir.mkdir(parents=True, exist_ok=True)
        config = render_fused_config(name, max_batch, input_size=converted.input_size)
        atomic_write_bytes(model_dir / 'config.pbtxt', config.encode('utf-8'))
        labels = render_labels_file(dict(enumerate(converted.class_names)))
        atomic_write_bytes(model_dir / 'labels.txt', labels.encode('utf-8'))
        model_folder.place_native(built, version_dir)
    except BaseException:
        model_folder.roll_back(model_dir, version_dir, saved, keep_folder=keep_folder)
        raise
