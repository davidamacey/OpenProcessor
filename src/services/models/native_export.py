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
from src.domain.model_families import MODEL_TASKS, SERVED_ARCHITECTURES, SERVED_TASKS
from src.services.models import model_folder
from src.services.training.yolo_labels import render_labels_file
from src.utils.atomic_write import atomic_write_bytes
from src.utils.class_names import normalize_class_name


if TYPE_CHECKING:
    from pathlib import Path

REFUSED = 'model_refused'
FAMILY_NOT_SERVED = 'family_not_served'
CLASS_NAMES_INVALID = 'class_names_invalid'
TASK_NOT_SERVED = 'task_not_served'


@dataclass(frozen=True)
class ConvertedModel:
    """What the verified manifest says about a converted detector."""

    architecture: str
    class_names: tuple[str, ...]
    input_size: int
    task: str


def _refused(folder: Path, why: str) -> JobFailedError:
    return JobFailedError(REFUSED, f'{folder.name}: {why}')


def refuse_family(architecture: str) -> JobFailedError | None:
    """``family_not_served`` for an architecture the engine builds no template for, else ``None``.

    The list is ``SERVED_ARCHITECTURES``, the one the Rust crate ``yolors`` is held to by
    ``contracts/json/yolo_architectures.json``.
    """
    if architecture in SERVED_ARCHITECTURES:
        return None
    return JobFailedError(
        FAMILY_NOT_SERVED,
        f'the {architecture!r} family is not served; the engine serves {", ".join(SERVED_ARCHITECTURES)}',
    )


def refuse_task(task: str) -> JobFailedError | None:
    """``task_not_served`` for a model whose head is of a task this release does not serve, else ``None``."""
    if task in SERVED_TASKS:
        return None
    served = ', '.join(repr(name) for name in SERVED_TASKS)
    absent = ', '.join(name for name in MODEL_TASKS if name not in SERVED_TASKS)
    return JobFailedError(
        TASK_NOT_SERVED,
        f"the model's task is {task!r}; this release serves {served} (not in this release: {absent})",
    )


def _unusable_class_names(names: tuple[str, ...]) -> list[str]:
    """The names that cannot be a registry class or a line of ``labels.txt``, and every name that folds to
    the same slug as another: an empty name, edge whitespace, a character that does not print (a line
    break included), a name with no letter or digit a-z, 0-9, and a duplicate under
    :func:`normalize_class_name`, the one name-equality rule (class identity is the name)."""
    unusable: list[str] = []
    first_of: dict[str, str] = {}
    for name in names:
        slug = normalize_class_name(name)
        if not name or name != name.strip() or not name.isprintable() or not slug:
            unusable.append(name)
        elif slug in first_of:
            unusable += [] if first_of[slug] in unusable else [first_of[slug]]
            unusable.append(name)
        else:
            first_of[slug] = name
    return unusable


def read_converted(folder: Path) -> ConvertedModel:
    """The facts of the converted model in ``folder``.

    Raises:
        JobFailedError: ``model_refused``: no manifest, a manifest whose numeric verification did
            not pass, or one whose input is not a square image. ``task_not_served``: a model that is
            not a detector.
            ``family_not_served``: an architecture the engine has no template for.
            ``class_names_invalid``: a class name the registry or ``labels.txt`` cannot hold.
    """
    path = folder / model_folder.MANIFEST_FILE
    try:
        manifest: dict[str, Any] = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise _refused(folder, f'the conversion left no readable {path.name}: {exc}') from exc
    if not (manifest.get('verification') or {}).get('passed'):
        raise _refused(folder, 'the converted weights did not pass verification')
    task = str(manifest.get('task'))
    refusal = refuse_task(task)
    if refusal is not None:
        raise refusal
    architecture = str(manifest.get('architecture'))
    refusal = refuse_family(architecture)
    if refusal is not None:
        raise refusal
    shape = manifest.get('input_shape') or []
    if len(shape) != 3 or shape[1] != shape[2]:
        raise _refused(folder, f'expected a square [3, S, S] input, got {shape!r}')
    names = tuple(str(name) for name in manifest.get('class_names') or ())
    if not names:
        raise _refused(folder, 'the model has no class names')
    unusable = _unusable_class_names(names)
    if unusable:
        raise JobFailedError(
            CLASS_NAMES_INVALID,
            'these class names cannot be used (empty, edge whitespace, a character that does not print, '
            'no letter or digit a-z or 0-9, or the same name as another once folded): '
            + ', '.join(repr(name) for name in unusable),
        )
    return ConvertedModel(architecture, names, int(shape[1]), task)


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
