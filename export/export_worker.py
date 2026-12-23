"""What an export job runs: the restricted load, the conversion and the placement of the model.

The Celery handler of the ``gpu_export`` queue is ``export/export_tasks.py``; this module is its part
with no database in it, so it runs (and is tested) on its own. ``POST /models/upload`` and
``POST /models/{name}/export`` start the job; the worker converts the weights with the native
converter of the family (``weights.yolo``: verified FP32 safetensors plus ``model.json``, the
numbers checked against PyTorch or ONNX Runtime on two public photos) and places the result in the
model repository the frame engine serves (``src/services/models/native_export.py``), with the
uploaded file kept beside it as the model's source. The TensorRT engines the frame engine's settings
need for the model are then built from that source by the script that builds the product's engines
(``src/services/models/engine_build.py``), before the upload replaces the stored weights: an engine the
settings require that cannot be built refuses the export and puts the repository back.
"""

from __future__ import annotations

import asyncio
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from weights import common, yolo_onnx

from src.clients.engine_needs import EngineNeedsUnavailableError
from src.domain.job_failure import JobFailedError
from src.services.models import convert_run, model_folder, native_export
from src.services.models.engine_build import EngineBuild, EngineBuilder, EngineBuildFailedError
from src.services.models.model_export import SOURCE_SUFFIXES, StagedUpload, validate_pytorch_model


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

STAGED_UPLOAD_GLOBS = tuple(f'.upload-*{suffix}' for suffix in SOURCE_SUFFIXES)
STAGED_UPLOAD_MAX_AGE_S = 6 * 3600.0
_CONVERTED = 'native'
ENGINE_BUILD_FAILED = 'engine_build_failed'
ENGINE_UNAVAILABLE = 'engine_unavailable'


@dataclass(frozen=True)
class BuiltModel:
    """A model placed in the repository: its version and what its manifest says."""

    version: int
    converted: native_export.ConvertedModel
    engines: EngineBuild


def _declared_task(source: Path) -> str | None:
    """The task an Ultralytics ONNX export declares in its metadata; ``None`` when the file declares none or cannot
    be read (the conversion then refuses it with its reason)."""
    try:
        return yolo_onnx.metadata(yolo_onnx.load_onnx(source)).get('task')
    except common.ConversionError:
        return None


def check_source(source: Path) -> None:
    """The restricted load of a ``.pt``: it must be a YOLO detection model of a family the engine serves.

    The load refuses anything but the Ultralytics allow-list of classes, so a pickle that names
    another function is never run. The task is read from the model's head, and the family from the loaded
    checkpoint (YOLOv9, YOLOv10 and YOLO12 load fine and would only fail later in the converter with a
    module message). An ``.onnx`` says its task in its metadata; the rest of it is read by the
    conversion, which refuses a graph that is not an Ultralytics detection export.
    ``native_export.read_converted`` holds the task and family checks again for every source.

    Raises:
        JobFailedError: ``task_not_served``; ``model_refused``, with the load's message;
            ``family_not_served``.
    """
    if source.suffix == '.onnx':
        task = _declared_task(source)
        refusal = None if task is None else native_export.refuse_task(task)
    elif source.suffix == '.pt':
        is_valid, message, info = validate_pytorch_model(source)
        refusal = native_export.refuse_task(info['task']) if 'task' in info else None
        if refusal is None:
            if not is_valid:
                raise JobFailedError(native_export.REFUSED, message)
            refusal = native_export.refuse_family(info['architecture'])
    else:
        return
    if refusal is not None:
        raise refusal


def sweep_staged_uploads(
    directory: Path,
    in_use: set[str],
    *,
    older_than_s: float = STAGED_UPLOAD_MAX_AGE_S,
    now: float | None = None,
) -> list[Path]:
    """Remove the staged uploads in ``directory`` no active job will place; the paths removed.

    A job cancelled while queued, failed or lost leaves its ``.upload-*.pt`` or ``.upload-*.onnx`` file. ``in_use`` holds the
    ``staged_file`` of every active ``model_export`` job; a file younger than the bound may belong
    to an upload whose job row is not committed yet. Only the staged name is matched, so a placed
    weights file is never touched.
    """
    cutoff = (time.time() if now is None else now) - older_than_s
    removed: list[Path] = []
    for path in sorted(p for glob in STAGED_UPLOAD_GLOBS for p in directory.glob(glob)):
        if str(path) in in_use or not path.is_file() or path.stat().st_mtime > cutoff:
            continue
        path.unlink(missing_ok=True)
        removed.append(path)
    return removed


async def convert_source(
    source: Path,
    scratch: Path,
    *,
    name: str,
    version: int,
    cancelled: Callable[[], bool],
    source_url: str | None = None,
) -> Path | None:
    """Convert ``source`` into ``scratch``; the folder, or ``None`` when the job was cancelled.

    The folder keeps ``source`` beside the converted pair (``model_folder.keep_source``): the model's
    TensorRT engine is built from it (``export/trt/build_engines.py``).

    Raises:
        JobFailedError: ``model_refused``: the converter refused the model or its numbers differ.
        RuntimeError: the converter crashed, which says nothing about the model.
    """
    built = scratch / _CONVERTED
    cmd = convert_run.convert_command(
        source, built, name=name, version=version, source_url=source_url or f'upload:{name}'
    )
    result = await convert_run.run_convert(cmd, cancelled=cancelled)
    if result.cancelled:
        return None
    if result.returncode != 0:
        reason = result.refusal
        if reason is not None:
            raise JobFailedError(native_export.REFUSED, reason)
        raise RuntimeError(
            f'the conversion crashed (exit {result.returncode}):\n' + '\n'.join(result.tail)
        )
    try:
        common.require_loadable(built)
    except common.VerificationError as exc:
        raise JobFailedError(native_export.REFUSED, str(exc)) from exc
    model_folder.keep_source(source, built)
    return built


async def _engines(
    name: str, models_dir: Path, build_engines: EngineBuilder, cancelled: Callable[[], bool]
) -> EngineBuild | None:
    """The engines of the placed model ``name``; ``None`` when cancelled.

    Raises:
        JobFailedError: ``engine_build_failed`` or ``engine_unavailable``, with the reason.
    """
    try:
        return await build_engines(name, models_dir, cancelled=cancelled)
    except EngineBuildFailedError as exc:
        raise JobFailedError(ENGINE_BUILD_FAILED, str(exc)) from exc
    except EngineNeedsUnavailableError as exc:
        raise JobFailedError(ENGINE_UNAVAILABLE, str(exc)) from exc


async def build_model(
    job: dict[str, Any],
    models_dir: Path,
    *,
    cancelled: Callable[[], bool],
    on_stage: Callable[[str], Awaitable[None]],
    build_engines: EngineBuilder,
) -> BuiltModel | None:
    """Convert the job's weights, place them in ``models_dir`` as a new version of the model and build its
    TensorRT engines with ``build_engines``.

    ``None`` when the job was cancelled, with nothing left behind. A refused model raises
    ``JobFailedError`` and leaves the repository as it found it. An upload replaces the stored
    weights only after the conversion was verified and the engines were built, so a refused upload
    replaces nothing; a staged file that was not placed is removed, a stored file never.

    Raises:
        FileNotFoundError: the weights are not there.
        JobFailedError: ``model_refused``; ``engine_build_failed`` (an engine the settings require could
            not be built); ``engine_unavailable`` (the frame engine did not say which engines it needs).
    """
    name = str(job['served_name'])
    stored = Path(job['source_file'])
    staged = job.get('staged_file')
    upload = StagedUpload(Path(staged), stored) if staged else None
    source = upload.path if upload else stored
    if not source.is_file():
        raise FileNotFoundError(f'weights not found: {source}')
    placed = False
    try:
        await on_stage('validating')
        await asyncio.to_thread(check_source, source)
        await on_stage('exporting')
        model_dir = models_dir / name
        version = model_folder.next_version(model_dir)
        saved = await asyncio.to_thread(model_folder.read_model_level_files, model_dir)
        keep_folder = bool(model_folder.existing_versions(model_dir))
        with tempfile.TemporaryDirectory(prefix='op-export-') as scratch:
            built = await convert_source(
                source, Path(scratch), name=name, version=version, cancelled=cancelled
            )
            if built is None:
                return None
            converted = await asyncio.to_thread(native_export.read_converted, built)
            await asyncio.to_thread(
                native_export.install,
                built,
                model_dir,
                name=name,
                version=version,
                max_batch=int(job['max_batch']),
                converted=converted,
            )
        await on_stage('building')
        engines: EngineBuild | None = None
        try:
            built_engines = await _engines(name, models_dir, build_engines, cancelled)
            # a cancel that came as the last engine finished still takes the model back out
            engines = None if cancelled() else built_engines
        finally:
            # a refused, failed or cancelled engine build takes the placed version back out
            if engines is None:
                await asyncio.to_thread(
                    model_folder.roll_back,
                    model_dir,
                    model_dir / str(version),
                    saved,
                    keep_folder=keep_folder,
                )
        if engines is None:
            return None
        if upload:
            upload.place()
        placed = True
        return BuiltModel(version, converted, engines)
    finally:
        if upload and not placed:
            upload.discard()
