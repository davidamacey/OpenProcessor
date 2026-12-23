"""Promote a trained YOLO26 run into the model repository, served by the frame engine.

The run's ``best.pt`` is converted to the engine's own format (``model.json`` and ``model.safetensors``,
``export/weights/yolo.py``, numerically verified against the checkpoint) and the frame engine loads,
warms and serves it through its repository API (``src/clients/engine_control.py``).

1. ``POST {api_prefix}/train/promote/{job_id}`` validates and queues a ``promote`` job on the
   ``gpu_export`` queue; the model-export worker (export image) runs it.
2. The run's ``best.onnx`` (next to ``best.pt``) must carry the NMS-free ``[300, 6]`` head.
3. The injected :class:`NativeConverter` (``export/promote_tasks.py``) writes the converted model
   folder into a scratch directory, outside the repository.
4. Only then is ``models/<name>/<version>/`` (the converted files and the kept checkpoint) placed,
   the ``models`` and ``promotions`` rows stored, and ``config.pbtxt`` (the fused-detector config,
   ``src/domain/fused_detector_config.py``), ``labels.txt`` and ``class_remap.json`` written from
   the rows.
5. The injected :class:`~src.services.models.engine_build.EngineBuilder` builds the TensorRT engines
   the frame engine's settings need for the model, from the kept checkpoint, with the script that
   builds the product's engines (``export/trt/build_engines.py``); an engine the settings require
   that cannot be built fails the promote.
6. The engine loads the model, and two warm-up inferences (batch 1 and the max batch) run.

A promote that cannot complete leaves the repository as it found it: the rows are withdrawn, the
model is unloaded if anything loaded it meanwhile, the new version directory goes, a model with no
earlier version loses its whole folder (never a config-only folder the engine lists but cannot
serve) and an earlier version gets its files back.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from src.config.model_repo import model_repo_dir
from src.core.logging import get_logger
from src.domain.fused_detector_config import DEFAULT_MAX_BATCH, render_fused_config
from src.domain.onnx_head import nms_free_head_problem
from src.services.models import model_folder
from src.services.models.model_repository import REPOSITORY_NAME_RE
from src.services.training import model_registry
from src.services.training.model_load import ModelLoadControl, release_withdrawn_model
from src.services.training.promote_errors import (
    CheckpointNotFoundError,
    EngineBuildError,
    ModelNameConflictError,
    ModelNotPromotedError,
    ModelUnloadError,
    PromoteError,
)
from src.services.training.yolo_labels import DEFAULT_INPUT_SIZE, render_labels_file


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence

    from src.services.models.engine_build import EngineBuild, EngineBuilder
    from src.services.training.job_models import TrainJobStatus


logger = get_logger(__name__)


NATIVE_FOLDER = 'native'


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

    async def record(self, *, served_name: str, served_version: int) -> RecordedPromotion: ...

    async def withdraw(self) -> None: ...


@dataclass(frozen=True)
class PromoteResult:
    """Returned to the API caller."""

    job_id: str
    served_name: str
    onnx_path: str
    config_path: str
    labels_path: str
    frame_engine_loaded: bool
    version: str = '1'
    class_remap_source: str = 'none'
    # promote() runs a warm-up inference at batch 1 and at max_batch_size once the model is
    # loaded, so the first real request does not pay the engine's first-run setup. True only
    # when that did not fully happen (the engine unreachable or a warm-up request failed).
    cold_start_expected_on_first_inference: bool = True
    # Set when an engine the settings only prefer (`auto`) was not built: the model is served on rust.
    engine_message: str | None = None


@dataclass(frozen=True)
class UnloadResult:
    """Returned to the API caller by :meth:`ModelPromoter.unload`."""

    served_name: str
    frame_engine_unloaded: bool
    directory_removed: bool


# =============================================================================
# Service
# =============================================================================


class ModelPromoter(ModelLoadControl):
    """Promote a trained YOLO26 checkpoint into the engine.

    Threading: this service is stateless after construction; safe to
    instantiate per-request inside a FastAPI handler (no async lock
    needed). The two filesystem mutations (copy + writes) happen on a
    thread executor so we don't block the event loop on slow NFS.
    """

    def __init__(
        self,
        *,
        engine_models_dir: Path | None = None,
    ) -> None:
        # Resolved from OP_MODEL_REPO at construction time (not import time), so a caller that
        # doesn't pass it explicitly still gets whatever this container's env actually says, and
        # tests can monkeypatch os.environ per-test.
        self.engine_models_dir = (
            engine_models_dir if engine_models_dir is not None else model_repo_dir()
        )

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    async def promote(
        self,
        *,
        status: TrainJobStatus,
        served_name: str,
        recorder: PromotionRecorder,
        native_converter: NativeConverter,
        engine_builder: EngineBuilder,
        max_batch_size: int = DEFAULT_MAX_BATCH,
        input_size: int = DEFAULT_INPUT_SIZE,
        overwrite: bool = False,
        on_phase: Callable[[str], Awaitable[None]] | None = None,
    ) -> PromoteResult:
        """Convert the checkpoint, place it as a new version, record it, build its TensorRT engines,
        load it and warm it up.

        ``on_phase`` (optional) is told ``'exporting'`` (checks of the trained ONNX),
        ``'building'`` (the conversion, placing the version, the rows and the TensorRT engines),
        ``'loading'`` (the engine load) and ``'warming'`` (warm-up inferences) as each begins.

        Args:
            status: The trained run's TrainJobStatus; ``checkpoint_path`` locates the ONNX.
            served_name: Model name (alphanumeric with ``_`` or ``-``).
            recorder: Stores the promotion rows once the version directory is placed;
                ``labels.txt`` is rendered from the stored labels, and the rows are withdrawn if
                a later step fails.
            native_converter: Converts the checkpoint for the frame engine (the export image's
                converter; the engine reads FP32 weights and takes its batching from
                ``config.pbtxt``).
            engine_builder: Builds the TensorRT engines the frame engine needs for the placed model
                (``engine_build.build_model_engines`` in the export image).
            max_batch_size: The model's ``max_batch_size`` in ``config.pbtxt``.
            input_size: Square input side of the model.
            overwrite: Refuse (409) when the name already serves a version, unless ``True``;
                a new version is then added beside the old one.
            on_phase: Phase callback.

        Returns:
            :class:`PromoteResult` with the on-disk paths and load status.
        """
        if not REPOSITORY_NAME_RE.fullmatch(served_name):
            msg = f'invalid served_name {served_name!r}: must be lowercase letters and digits with optional _ or -'
            raise PromoteError(msg, status_code=400)

        if on_phase:
            await on_phase('exporting')
        onnx_src = self._locate_onnx(status)
        head_problem = await asyncio.to_thread(nms_free_head_problem, onnx_src)
        if head_problem:
            msg = f'job {status.job_id}: {onnx_src.name} cannot be served as YOLO26: {head_problem}'
            raise PromoteError(msg, status_code=422)

        model_dir = self.engine_models_dir / served_name
        existing_versions = model_folder.existing_versions(model_dir)
        # Only a served version is protected by ``overwrite``: a folder with no version is the
        # leftover of a failed promote and is replaced.
        if existing_versions and not overwrite:
            raise ModelNameConflictError(served_name)
        if existing_versions:
            logger.warning(
                'train_promote_overwrite',
                served_name=served_name,
                existing_versions=[str(v) for v in existing_versions],
            )
        # The engine serves the highest numbered version, so a
        # re-promote adds a version and never touches the one being served.
        next_version = model_folder.next_version(model_dir)
        version_dir = model_dir / str(next_version)

        if on_phase:
            await on_phase('building')
        with tempfile.TemporaryDirectory(prefix='op-promote-') as scratch:
            built = Path(scratch) / NATIVE_FOLDER
            await native_converter(
                self._locate_checkpoint(status, onnx_src),
                built,
                name=served_name,
                version=next_version,
            )
            if not await asyncio.to_thread(model_folder.is_native_model, built):
                raise EngineBuildError(
                    f'job {status.job_id}: the conversion of {onnx_src.name} returned but left '
                    f'no {model_folder.MANIFEST_FILE} and {model_folder.WEIGHTS_FILE}'
                )
            saved = await asyncio.to_thread(model_folder.read_model_level_files, model_dir)
            await asyncio.to_thread(model_folder.place_native, built, version_dir)

        # The rows come first: labels.txt and class_remap.json are rendered from what was stored,
        # so the registry, not a side file, says what the model's outputs mean (class identity is
        # the name). Any failure from here withdraws the rows and puts the repository back.
        try:
            recorded = await recorder.record(served_name=served_name, served_version=next_version)
            config_path = model_dir / 'config.pbtxt'
            labels_path = model_dir / 'labels.txt'
            config = render_fused_config(served_name, max_batch_size, input_size=input_size)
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
            engines = await self._build_engines(engine_builder, served_name)
            if on_phase:
                await on_phase('loading')
            loaded = await self._trigger_load(served_name)
            warmed = loaded and await self._warm_up(
                served_name, input_size, max_batch_size, on_phase=on_phase
            )
        except BaseException:
            logger.error(
                'train_promote_failed_rolling_back',
                served_name=served_name,
                version=str(next_version),
            )
            await recorder.withdraw()
            await asyncio.to_thread(
                model_folder.roll_back,
                model_dir,
                version_dir,
                saved,
                keep_folder=bool(existing_versions),
            )
            # After the files: nothing can load the withdrawn version again. The periodic reload brings an
            # earlier version back.
            await release_withdrawn_model(served_name)
            raise

        logger.info(
            'train_promote_ok',
            job_id=status.job_id,
            served_name=served_name,
            onnx=str(onnx_src),
            version=str(next_version),
            loaded=loaded,
        )

        return PromoteResult(
            job_id=status.job_id,
            served_name=served_name,
            onnx_path=str(onnx_src),
            config_path=str(config_path),
            labels_path=str(labels_path),
            frame_engine_loaded=loaded,
            version=str(next_version),
            class_remap_source=str(remap['source']) if remap is not None else 'none',
            cold_start_expected_on_first_inference=not warmed,
            engine_message=engines.message,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    async def _build_engines(self, engine_builder: EngineBuilder, served_name: str) -> EngineBuild:
        """The model's TensorRT engines (none when the settings need none).

        Raises:
            EngineBuildError: An engine the settings require could not be built, or the frame engine did
                not say which engines it needs, or the job was cancelled before the engines were built.
        """
        from src.clients.engine_needs import EngineNeedsUnavailableError
        from src.services.models.engine_build import EngineBuildFailedError

        try:
            built = await engine_builder(served_name, self.engine_models_dir)
        except (EngineBuildFailedError, EngineNeedsUnavailableError) as exc:
            raise EngineBuildError(str(exc), status_code=502) from exc
        if built is None:  # the job was cancelled
            raise EngineBuildError(f'the TensorRT engine build of {served_name} was stopped')
        if built.message:
            logger.warning(
                'train_promote_engine_not_built', served_name=served_name, why=built.message
            )
        return built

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
    # Unload — the mirror of promote(): the same engine repository calls and
    # the same on-disk model repo layout, so this is the one place either
    # operation is implemented.
    # ------------------------------------------------------------------

    async def unload(self, served_name: str) -> UnloadResult:
        """Unload ``served_name`` from the engine and remove its repo directory.

        Caller-side guardrails (active-model pointer, protected-model
        checks) are the router's job, not this method's — this is the
        mechanical "make the engine let go, then delete the files" half
        only. Order matters: we only ``rmtree`` *after* the engine confirms
        the unload succeeded (or that the model wasn't loaded in the
        first place), so we never delete files out from under a model
        the engine still thinks is live.
        """
        model_dir = self.engine_models_dir / served_name
        if not await asyncio.to_thread(model_dir.is_dir):
            raise ModelNotPromotedError(served_name)

        unloaded = await self._trigger_unload(served_name)
        if not unloaded:
            raise ModelUnloadError(
                f'the engine did not confirm unload for {served_name!r}; refusing to '
                'delete its model repo directory',
                status_code=502,
            )

        await asyncio.to_thread(shutil.rmtree, model_dir, ignore_errors=False)
        logger.info('train_unload_ok', served_name=served_name, model_dir=str(model_dir))

        return UnloadResult(
            served_name=served_name,
            frame_engine_unloaded=True,
            directory_removed=True,
        )


# =============================================================================
# Public API
# =============================================================================


async def promote_yolo26(
    *,
    status: TrainJobStatus,
    served_name: str,
    recorder: PromotionRecorder,
    native_converter: NativeConverter,
    engine_builder: EngineBuilder,
    max_batch_size: int = DEFAULT_MAX_BATCH,
    input_size: int = DEFAULT_INPUT_SIZE,
    overwrite: bool = False,
    promoter: ModelPromoter | None = None,
    on_phase: Callable[[str], Awaitable[None]] | None = None,
) -> PromoteResult:
    """Convenience wrapper. The promote job uses this; tests pass a custom promoter."""
    p = promoter or ModelPromoter()
    return await p.promote(
        status=status,
        served_name=served_name,
        recorder=recorder,
        native_converter=native_converter,
        engine_builder=engine_builder,
        max_batch_size=max_batch_size,
        input_size=input_size,
        overwrite=overwrite,
        **({'on_phase': on_phase} if on_phase is not None else {}),
    )


async def unload_promoted_model(
    served_name: str,
    *,
    promoter: ModelPromoter | None = None,
) -> UnloadResult:
    """Convenience wrapper. The router uses this; tests pass a custom promoter.

    Caller-side guardrails (active-model pointer, protected-model checks)
    belong in the router, not here — see :meth:`ModelPromoter.unload`.
    """
    p = promoter or ModelPromoter()
    result = await p.unload(served_name)
    # The directory is gone, so the model no longer serves: its live promotion ends.
    await model_registry.retire(served_name)
    return result
