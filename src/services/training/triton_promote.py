"""Promote a trained YOLO26 run into the model repository, served by the frame engine or by Triton.

The family decides what is placed. With ``yolo`` among ``OP_FRAME_ENGINE_NATIVE_FAMILIES`` the run's
``best.pt`` is converted to the engine's own format (``model.json`` and ``model.safetensors``,
``export/weights/yolo.py``, numerically verified against the checkpoint) and the frame engine loads,
warms and serves it through its repository API (``src/clients/engine_control.py``). Otherwise the
shipped Triton image carries the TensorRT backend only (``Dockerfile.triton``: "Every model of
the product is a TensorRT plan, and no engine is built in this container (they are built in the
export image)"), so the promote builds the engine first and serves the plan.

The steps are the same for both; where they say "engine" read "the plan or the converted model":

1. ``POST {api_prefix}/train/promote/{job_id}`` validates and queues a ``promote`` job on the
   ``gpu_export`` queue; the model-export worker (export image: TensorRT, ModelOpt) runs it.
2. The run's ``best.onnx`` (next to ``best.pt``) must carry the NMS-free ``[300, 6]`` head.
3. The injected :class:`EngineBuilder` (``export/promote_tasks.py``: ``export/yolo_trt_build.py``
   in a subprocess) builds the FP16, uint8-input plan into a scratch directory, outside the
   repository; the injected :class:`NativeConverter` writes the converted model folder there
   instead.
4. Only then is ``models/<triton_name>/<version>/model.plan`` (or the converted files) placed, the ``models`` and
   ``promotions`` rows stored, and ``config.pbtxt`` (the fused-detector config,
   ``src/domain/fused_detector_config.py``), ``labels.txt`` and ``class_remap.json`` written from
   the rows.
5. The server that holds the model loads it, and two warm-up inferences (batch 1 and the max batch) run.

A promote that cannot complete leaves the repository as it found it: the rows are withdrawn, the
new version directory goes, a model with no earlier version loses its whole folder (never a
config-only folder Triton lists but cannot serve) and an earlier version gets its files back.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from src.clients.model_server import forget_family, native_families
from src.config.model_repo import model_repo_dir
from src.core.logging import get_logger
from src.domain.fused_detector_config import DEFAULT_MAX_BATCH, render_fused_config
from src.domain.onnx_head import nms_free_head_problem
from src.services.training import model_registry
from src.services.training.promote_errors import (
    CheckpointNotFoundError,
    EngineBuildError,
    ModelNameConflictError,
    ModelNotPromotedError,
    PromoteError,
    TritonUnloadError,
)
from src.services.training.triton_http import TritonHttpControl
from src.services.training.triton_repo import resolve_triton_http_url
from src.services.training.yolo_triton_config import DEFAULT_INPUT_SIZE, render_labels_file


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence

    from src.services.training.job_models import TrainJobStatus


logger = get_logger(__name__)


# The model-level files a promote rewrites; a failed re-promote puts the served version's back.
MODEL_LEVEL_FILES = ('config.pbtxt', 'labels.txt', 'class_remap.json')
PLAN_FILE = 'model.plan'
NATIVE_FOLDER = 'native'
#: The files of a converted model (``export/weights/common.py``): the manifest the engine reads first and
#: the weights it names.
MANIFEST_FILE = 'model.json'
WEIGHTS_FILE = 'model.safetensors'


class EngineBuilder(Protocol):
    """Builds the TensorRT plan of ``onnx`` at ``plan``; raises :class:`EngineBuildError`.

    The API image carries no TensorRT: the production builder is the export image's
    (``export/promote_tasks.py``), injected by the job handler.
    """

    async def __call__(
        self, onnx: Path, plan: Path, *, max_batch: int, input_size: int, fp16: bool
    ) -> None: ...


class NativeConverter(Protocol):
    """Converts the trained checkpoint ``best.pt`` into the engine's model folder at ``out_dir``
    (``model.json`` and ``model.safetensors``, verified); raises :class:`EngineBuildError`.

    The API image carries no Ultralytics or PyTorch: the production converter is the export image's
    (``export/promote_tasks.py``), injected by the job handler.
    """

    async def __call__(
        self, checkpoint: Path, out_dir: Path, *, name: str, version: int
    ) -> None: ...


class RecordedPromotion(Protocol):
    """What a stored promotion tells the promoter to write: ``labels`` in model output order."""

    @property
    def labels(self) -> Sequence[str]: ...

    @property
    def class_remap(self) -> Mapping[str, object] | None: ...


class PromotionRecorder(Protocol):
    """Stores the promotion once the version directory exists and withdraws it on failure.

    ``labels.txt`` and ``class_remap.json`` are written from what ``record`` returns, so the rows
    in PostgreSQL are the source and the files their rendering.
    """

    async def record(self, *, triton_name: str, triton_version: int) -> RecordedPromotion: ...

    async def withdraw(self) -> None: ...


@dataclass(frozen=True)
class PromoteResult:
    """Returned to the API caller."""

    job_id: str
    triton_name: str
    onnx_path: str
    config_path: str
    labels_path: str
    triton_loaded: bool
    version: str = '1'
    class_remap_source: str = 'none'
    # promote() runs a warm-up inference at batch 1 and at max_batch_size once the plan is
    # loaded, so the first real request does not pay the engine's first-run setup. True only
    # when that did not fully happen (Triton unreachable or a warm-up request failed).
    cold_start_expected_on_first_inference: bool = True


@dataclass(frozen=True)
class UnloadResult:
    """Returned to the API caller by :meth:`TritonPromoter.unload`."""

    triton_name: str
    triton_unloaded: bool
    directory_removed: bool


# =============================================================================
# Service
# =============================================================================


class TritonPromoter(TritonHttpControl):
    """Promote a trained YOLO26 checkpoint into Triton.

    Threading: this service is stateless after construction; safe to
    instantiate per-request inside a FastAPI handler (no async lock
    needed). The two filesystem mutations (copy + writes) happen on a
    thread executor so we don't block the event loop on slow NFS.
    """

    def __init__(
        self,
        *,
        triton_models_dir: Path | None = None,
        triton_http_url: str | None = None,
        # Loading a plan and the max-batch warm-up on a busy card take well past 30 s; the
        # fail-soft-on-connection-error/5xx vs hard-fail-on-4xx distinction in _trigger_load
        # is unchanged.
        http_timeout: float = 300.0,
    ) -> None:
        # Resolved from OP_MODEL_REPO / OP_TRITON_HTTP_URL at
        # construction time (not import time), so a caller that doesn't
        # pass these explicitly still gets whatever this container's env
        # actually says, and tests can monkeypatch os.environ per-test.
        self.triton_models_dir = (
            triton_models_dir if triton_models_dir is not None else model_repo_dir()
        )
        self.triton_http_url = (
            triton_http_url if triton_http_url is not None else resolve_triton_http_url()
        ).rstrip('/')
        self.http_timeout = http_timeout

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    async def promote(
        self,
        *,
        status: TrainJobStatus,
        triton_name: str,
        recorder: PromotionRecorder,
        engine_builder: EngineBuilder,
        native_converter: NativeConverter | None = None,
        max_batch_size: int = DEFAULT_MAX_BATCH,
        input_size: int = DEFAULT_INPUT_SIZE,
        fp16: bool = True,
        overwrite: bool = False,
        on_phase: Callable[[str], Awaitable[None]] | None = None,
    ) -> PromoteResult:
        """Build the engine, place it as a new version, record it, load it and warm it up.

        ``on_phase`` (optional) is told ``'exporting'`` (checks of the trained ONNX),
        ``'building'`` (the TensorRT build), ``'loading'`` (placing the version, the rows and
        the Triton load) and ``'warming'`` (warm-up inferences) as each begins.

        Args:
            status: The trained run's TrainJobStatus; ``checkpoint_path`` locates the ONNX.
            triton_name: Triton model name (alphanumeric with ``_`` or ``-``).
            recorder: Stores the promotion rows once the version directory is placed;
                ``labels.txt`` is rendered from the stored labels, and the rows are withdrawn if
                a later step fails.
            engine_builder: Builds the TensorRT plan (the export image's builder).
            native_converter: Converts the checkpoint for the frame engine (the export image's
                converter); required while ``yolo`` is a native family, and then used instead of
                ``engine_builder`` (``fp16`` and the engine's batch profile do not apply: the
                engine reads FP32 weights and takes its batching from ``config.pbtxt``).
            max_batch_size: The engine's batch profile maximum and Triton's
                ``max_batch_size``.
            input_size: Square input side of the engine.
            fp16: Bake FP16 into the engine (``False`` builds FP32).
            overwrite: Refuse (409) when the name already serves a version, unless ``True``;
                a new version is then added beside the old one.
            on_phase: Phase callback.

        Returns:
            :class:`PromoteResult` with the on-disk paths and load status.
        """
        if not triton_name or not triton_name.replace('_', '').replace('-', '').isalnum():
            msg = f'invalid triton_name {triton_name!r}: must be alphanumeric with optional _ or -'
            raise PromoteError(msg, status_code=400)

        if on_phase:
            await on_phase('exporting')
        onnx_src = self._locate_onnx(status)
        head_problem = await asyncio.to_thread(nms_free_head_problem, onnx_src)
        if head_problem:
            msg = f'job {status.job_id}: {onnx_src.name} cannot be served as YOLO26: {head_problem}'
            raise PromoteError(msg, status_code=422)

        model_dir = self.triton_models_dir / triton_name
        existing_versions = self._existing_version_dirs(model_dir)
        # Only a served version is protected by ``overwrite``: a folder with no version is the
        # leftover of a failed promote and is replaced.
        if existing_versions and not overwrite:
            raise ModelNameConflictError(triton_name)
        if existing_versions:
            logger.warning(
                'train_promote_overwrite',
                triton_name=triton_name,
                existing_versions=[str(v) for v in existing_versions],
            )
        # Triton serves the highest numbered version (the default ``version_policy``), so a
        # re-promote adds a version and never touches the one being served.
        next_version = (max(existing_versions) + 1) if existing_versions else 1
        version_dir = model_dir / str(next_version)

        native = 'yolo' in native_families()
        if native and native_converter is None:
            raise PromoteError(
                'yolo is a native family but this worker has no converter for the frame engine',
                status_code=500,
            )
        if on_phase:
            await on_phase('building')
        with tempfile.TemporaryDirectory(prefix='op-promote-') as scratch:
            if native:
                assert native_converter is not None  # checked above
                built = Path(scratch) / NATIVE_FOLDER
                await native_converter(
                    self._locate_checkpoint(status, onnx_src),
                    built,
                    name=triton_name,
                    version=next_version,
                )
                if not await asyncio.to_thread(_is_native_model, built):
                    raise EngineBuildError(
                        f'job {status.job_id}: the conversion of {onnx_src.name} returned but left '
                        f'no {MANIFEST_FILE} and {WEIGHTS_FILE}'
                    )
                place = _place_native
            else:
                built = Path(scratch) / PLAN_FILE
                await engine_builder(
                    onnx_src, built, max_batch=max_batch_size, input_size=input_size, fp16=fp16
                )
                if not await asyncio.to_thread(built.is_file):
                    raise EngineBuildError(
                        f'job {status.job_id}: the build of {onnx_src.name} returned but left no engine'
                    )
                place = _place_plan
            if on_phase:
                await on_phase('loading')
            saved = await asyncio.to_thread(_read_model_level_files, model_dir)
            await asyncio.to_thread(place, built, version_dir)
            forget_family(triton_name)

        # The rows come first: labels.txt and class_remap.json are rendered from what was stored,
        # so the registry, not a side file, says what the model's outputs mean (class identity is
        # the name). Any failure from here withdraws the rows and puts the repository back.
        try:
            recorded = await recorder.record(triton_name=triton_name, triton_version=next_version)
            config_path = model_dir / 'config.pbtxt'
            labels_path = model_dir / 'labels.txt'
            config = render_fused_config(triton_name, max_batch_size, input_size=input_size)
            await asyncio.to_thread(config_path.write_text, config, encoding='utf-8')
            await asyncio.to_thread(
                labels_path.write_text,
                render_labels_file(dict(enumerate(recorded.labels))),
                encoding='utf-8',
            )
            remap = recorded.class_remap
            if remap is not None:
                # An operator reading the served model repo sees which registry ids this
                # model's dense ids map to; the rows stay the source.
                await asyncio.to_thread(
                    (model_dir / 'class_remap.json').write_text,
                    json.dumps({**remap, 'version': str(next_version)}, indent=2, sort_keys=True),
                    encoding='utf-8',
                )
            loaded = await self._trigger_load(triton_name)
            warmed = loaded and await self._warm_up(
                triton_name, input_size, max_batch_size, on_phase=on_phase
            )
        except BaseException:
            logger.error(
                'train_promote_failed_rolling_back',
                triton_name=triton_name,
                version=str(next_version),
            )
            await recorder.withdraw()
            await asyncio.to_thread(
                _roll_back, model_dir, version_dir, saved, keep_folder=bool(existing_versions)
            )
            forget_family(triton_name)
            raise

        logger.info(
            'train_promote_ok',
            job_id=status.job_id,
            triton_name=triton_name,
            onnx=str(onnx_src),
            version=str(next_version),
            loaded=loaded,
        )

        return PromoteResult(
            job_id=status.job_id,
            triton_name=triton_name,
            onnx_path=str(onnx_src),
            config_path=str(config_path),
            labels_path=str(labels_path),
            triton_loaded=loaded,
            version=str(next_version),
            class_remap_source=str(remap['source']) if remap is not None else 'none',
            cold_start_expected_on_first_inference=not warmed,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _existing_version_dirs(model_dir: Path) -> list[int]:
        """Return the numbered version subdirectories already under ``model_dir``.

        Triton's model repo layout numbers version dirs as plain integers
        (``1``, ``2``, ...); anything else (``config.pbtxt``, non-numeric dirs) is
        ignored. Empty list means "no version has ever been promoted here"
        even if the directory itself exists.
        """
        if not model_dir.is_dir():
            return []
        versions = [
            int(entry.name)
            for entry in model_dir.iterdir()
            if entry.is_dir() and entry.name.isdigit()
        ]
        return sorted(versions)

    @staticmethod
    def _locate_onnx(status: TrainJobStatus) -> Path:
        """Resolve the trained ONNX path from the run's status.

        The trainer writes ``best.onnx`` next to ``best.pt`` during the
        ``exporting`` state. ``status.checkpoint_path`` may carry
        either; we coerce to the .onnx form.
        """
        ckpt = getattr(status, 'checkpoint_path', None)
        if not ckpt:
            raise CheckpointNotFoundError(status.job_id, Path('<unknown>'))
        ckpt_path = Path(ckpt)
        if ckpt_path.suffix == '.onnx':
            onnx_path = ckpt_path
        else:
            onnx_path = ckpt_path.with_suffix('.onnx')
        if not onnx_path.is_file():
            raise CheckpointNotFoundError(status.job_id, onnx_path)
        return onnx_path

    @staticmethod
    def _locate_checkpoint(status: TrainJobStatus, onnx_src: Path) -> Path:
        """The run's ``best.pt`` (next to ``best.onnx``): the converter reads the checkpoint, whose
        modules define the graph, not the exported ONNX."""
        checkpoint = onnx_src.with_suffix('.pt')
        if not checkpoint.is_file():
            raise CheckpointNotFoundError(status.job_id, checkpoint)
        return checkpoint

    # ------------------------------------------------------------------
    # Unload — the mirror of promote(): reuses the same
    # ``/v2/repository/models/<name>/{load,unload}`` Triton control
    # endpoint and the same on-disk model repo layout, so this is the one
    # place either operation is implemented.
    # ------------------------------------------------------------------

    async def unload(self, triton_name: str) -> UnloadResult:
        """Unload ``triton_name`` from Triton and remove its repo directory.

        Caller-side guardrails (active-model pointer, protected-model
        checks) are the router's job, not this method's — this is the
        mechanical "make Triton let go, then delete the files" half
        only. Order matters: we only ``rmtree`` *after* Triton confirms
        the unload succeeded (or that the model wasn't loaded in the
        first place), so we never delete files out from under a model
        Triton still thinks is live.
        """
        model_dir = self.triton_models_dir / triton_name
        if not await asyncio.to_thread(model_dir.is_dir):
            raise ModelNotPromotedError(triton_name)

        unloaded = await self._trigger_unload(triton_name)
        if not unloaded:
            raise TritonUnloadError(
                f'triton did not confirm unload for {triton_name!r}; refusing to '
                'delete its model repo directory',
                status_code=502,
            )

        await asyncio.to_thread(shutil.rmtree, model_dir, ignore_errors=False)
        forget_family(triton_name)
        logger.info('train_unload_ok', triton_name=triton_name, model_dir=str(model_dir))

        return UnloadResult(
            triton_name=triton_name,
            triton_unloaded=True,
            directory_removed=True,
        )


# =============================================================================
# Repository writes (run on a worker thread)
# =============================================================================


def _read_model_level_files(model_dir: Path) -> dict[str, bytes]:
    """The model-level files as they are before a promote rewrites them."""
    return {
        name: (model_dir / name).read_bytes()
        for name in MODEL_LEVEL_FILES
        if (model_dir / name).is_file()
    }


def _place_plan(built: Path, version_dir: Path) -> None:
    """Make ``version_dir/model.plan`` from the built plan; the directory appears complete.

    The plan is copied under a dotted name and renamed, so Triton never sees a half-written
    engine.
    """
    version_dir.mkdir(parents=True, exist_ok=False)
    staging = version_dir / f'.{PLAN_FILE}.partial'
    try:
        shutil.copyfile(built, staging)
        staging.replace(version_dir / PLAN_FILE)
    except BaseException:
        shutil.rmtree(version_dir, ignore_errors=True)
        raise


def _is_native_model(folder: Path) -> bool:
    return all((folder / name).is_file() for name in (MANIFEST_FILE, WEIGHTS_FILE))


def _place_native(built: Path, version_dir: Path) -> None:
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


def _roll_back(
    model_dir: Path, version_dir: Path, saved: Mapping[str, bytes], *, keep_folder: bool
) -> None:
    """Undo a promote that placed ``version_dir`` but did not complete.

    With an earlier served version (``keep_folder``) only the new version goes and the
    model-level files return to what they were. Without one the whole folder goes: a folder
    holding a config and no version is a model Triton lists but cannot serve.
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


# =============================================================================
# Public API
# =============================================================================


async def promote_yolo26_to_triton(
    *,
    status: TrainJobStatus,
    triton_name: str,
    recorder: PromotionRecorder,
    engine_builder: EngineBuilder,
    native_converter: NativeConverter | None = None,
    max_batch_size: int = DEFAULT_MAX_BATCH,
    input_size: int = DEFAULT_INPUT_SIZE,
    fp16: bool = True,
    overwrite: bool = False,
    promoter: TritonPromoter | None = None,
    on_phase: Callable[[str], Awaitable[None]] | None = None,
) -> PromoteResult:
    """Convenience wrapper. The promote job uses this; tests pass a custom promoter."""
    p = promoter or TritonPromoter()
    return await p.promote(
        status=status,
        triton_name=triton_name,
        recorder=recorder,
        engine_builder=engine_builder,
        native_converter=native_converter,
        max_batch_size=max_batch_size,
        input_size=input_size,
        fp16=fp16,
        overwrite=overwrite,
        **({'on_phase': on_phase} if on_phase is not None else {}),
    )


async def unload_triton_model(
    triton_name: str,
    *,
    promoter: TritonPromoter | None = None,
) -> UnloadResult:
    """Convenience wrapper. The router uses this; tests pass a custom promoter.

    Caller-side guardrails (active-model pointer, protected-model checks)
    belong in the router, not here — see :meth:`TritonPromoter.unload`.
    """
    p = promoter or TritonPromoter()
    result = await p.unload(triton_name)
    # The directory is gone, so the model no longer serves: its live promotion ends.
    await model_registry.retire(triton_name)
    return result
