"""The 0.8.0 upgrade of a detector a person uploaded or promoted in 0.7.0: convert it again, in place.

A model made by ``POST /models/upload`` or by promoting a training run has, in 0.7.0, only a TensorRT
engine (``models/<name>/<version>/model.plan``), which the 0.8.0 engine cannot load. The installer runs this
after the stack is healthy, in the ``model-export-worker`` image (it reads the database and the run
outputs)::

    python /app/export/convert_legacy.py NAME [NAME ...]

For each name the source is, in this order, the weights kept by the upload (``pytorch_models/``,
``stored_source``) or the checkpoint of the training run behind the live promotion (the one the promote
converter reads, ``best.pt``). It is converted by the same converter as ``POST /models/{name}/export``
(``weights.yolo``: verified FP32 safetensors plus ``model.json``) and placed into the SAME version folder, next
to the old engine file, so the version number and every row that names it stay true. ``config.pbtxt``,
``labels.txt`` and ``class_remap.json`` were written by 0.7.0 from the same renderers and stay as they are;
the converted model must have as many classes as ``labels.txt`` has lines.

One line per name on stdout, tab separated: ``converted NAME VERSION``, ``failed NAME REASON`` or ``skipped NAME REASON`` (nothing says where the
model came from: an old engine the install left, or an upload whose weights were deleted). A model that
cannot be converted is never half placed. Exit 1 when a name failed, else 0.
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING


# The export scripts import their siblings by bare name (they run as scripts).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_worker import convert_source
from sqlalchemy.exc import SQLAlchemyError

from src.domain.job_failure import JobFailedError
from src.services.models import model_folder, native_export


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

CONVERTED, FAILED, SKIPPED = 'converted', 'failed', 'skipped'
LEGACY_ENGINE = 'model.plan'
DEFAULT_MODELS_DIR = Path('/app/models')
UPLOAD_FIX = 'upload it again: POST /models/upload'
PROMOTE_FIX = (
    'promote the run again: POST /curation/projects/<project>/train/promote/<run job id> '
    'with "overwrite": true'
)


class LegacyError(Exception):
    """A model that cannot be converted here; the message says why and what to do."""


class NoSourceError(LegacyError):
    """Nothing says where the model came from: no stored weights and no promotion. It is an old engine
    the install left (or an upload whose weights were deleted), so it is reported, not called a failure."""


def legacy_version(models_dir: Path, name: str) -> tuple[int, bool] | None:
    """``(version, needs conversion)`` of the version the engine serves (the highest), or ``None`` when
    the model has no version folder."""
    versions = model_folder.existing_versions(models_dir / name)
    if not versions:
        return None
    folder = models_dir / name / str(versions[-1])
    return versions[-1], not model_folder.is_native_model(folder) and (
        folder / LEGACY_ENGINE
    ).is_file()


def _check_labels(model_dir: Path, converted: native_export.ConvertedModel) -> None:
    labels = model_dir / 'labels.txt'
    if not labels.is_file():
        return
    count = len([line for line in labels.read_text(encoding='utf-8').splitlines() if line.strip()])
    if count != len(converted.class_names):
        raise LegacyError(
            f'the weights have {len(converted.class_names)} classes but labels.txt has {count}; '
            'the model is left as it is'
        )


async def convert_in_place(models_dir: Path, name: str, source: Path, version: int) -> None:
    """Convert ``source`` and place the pair into ``models_dir/name/version``.

    Raises:
        LegacyError: the converter refused the model, the classes do not match ``labels.txt``, or the
            placement failed; the folder is as it was.
    """
    model_dir = models_dir / name
    with tempfile.TemporaryDirectory(prefix='op-upgrade-') as scratch:
        try:
            built = await convert_source(
                source,
                Path(scratch),
                name=name,
                version=version,
                cancelled=lambda: False,
                source_url=f'upgrade:{name}',
            )
            assert built is not None  # nothing cancels here
            converted = native_export.read_converted(built)
        except (JobFailedError, RuntimeError) as exc:
            raise LegacyError(f'the converter refused {source.name}: {exc}') from exc
        _check_labels(model_dir, converted)
        try:
            model_folder.place_native_over(built, model_dir / str(version))
        except OSError as exc:
            raise LegacyError(f'placing the converted model failed: {exc}') from exc


async def _source_of(
    name: str,
    uploaded: Callable[[str], Path | None],
    promoted: Callable[[str], Awaitable[Path | None]],
) -> Path:
    stored = uploaded(name)
    if stored is not None:
        return stored
    try:
        found = await promoted(name)
    except (SQLAlchemyError, OSError) as exc:
        raise LegacyError(f'the database could not be read for the run behind it ({exc})') from exc
    if found is None:
        raise NoSourceError(
            f'no stored weights and no live promotion to read a checkpoint from; {UPLOAD_FIX}, '
            f'or {PROMOTE_FIX}'
        )
    return found


async def convert_all(
    models_dir: Path,
    names: Sequence[str],
    *,
    uploaded: Callable[[str], Path | None],
    promoted: Callable[[str], Awaitable[Path | None]],
) -> dict[str, tuple[str, str]]:
    """Convert each name; ``name -> (status, version or the reason)`` with status ``converted``,
    ``failed`` or ``skipped`` (nothing says where the model came from). A model whose served version
    already holds a converted model counts as converted."""
    outcome: dict[str, tuple[str, str]] = {}
    for name in names:
        if name in {'', '.', '..'} or Path(name).name != name:
            outcome[name] = (FAILED, 'not a model name')
            continue
        found = legacy_version(models_dir, name)
        if found is None:
            outcome[name] = (FAILED, 'the model has no version folder in the model repository')
            continue
        version, needs = found
        if not needs:
            outcome[name] = (CONVERTED, str(version))
            continue
        try:
            source = await _source_of(name, uploaded, promoted)
            await convert_in_place(models_dir, name, source, version)
        except NoSourceError as exc:
            outcome[name] = (SKIPPED, str(exc))
        except LegacyError as exc:
            outcome[name] = (FAILED, str(exc))
        else:
            outcome[name] = (CONVERTED, str(version))
    return outcome


async def promoted_checkpoint(name: str) -> Path | None:
    """The ``best.pt`` of the run behind the live promotion of ``name``, if it is still there."""
    from src.services.training import model_registry

    found = await model_registry.promoted_source(name)
    if found is None:
        return None
    checkpoint = (
        None if found.checkpoint_path is None else Path(found.checkpoint_path).with_suffix('.pt')
    )
    if checkpoint is None or not checkpoint.is_file():
        raise LegacyError(
            f'it was promoted from the run {found.run_job_id} of project {found.project_slug}, whose '
            f'checkpoint is gone; {PROMOTE_FIX}'
        )
    return checkpoint


def uploaded_source(name: str) -> Path | None:
    from src.services.models.model_export import stored_source

    return stored_source(name)


def main(argv: Sequence[str] | None = None) -> int:
    names = list(sys.argv[1:] if argv is None else argv)
    outcome = asyncio.run(
        convert_all(
            DEFAULT_MODELS_DIR, names, uploaded=uploaded_source, promoted=promoted_checkpoint
        )
    )
    for name, (status, detail) in outcome.items():
        print('\t'.join((status, name, detail.replace('\n', ' '))), flush=True)
    return 1 if any(status == FAILED for status, _ in outcome.values()) else 0


if __name__ == '__main__':
    raise SystemExit(main())
