"""Build the TensorRT engines an install needs, and keep the folder of engines honest.

    python export/trt/build_engines.py --needed needed.jsonl --models-dir /app/models

``needed.jsonl`` is the frame engine's answer to "which engines do my settings need" (plan 09 section 4.3), one
JSON object per line::

    {
        'model': 'yolo26_small_trt',
        'version': 1,
        'family': 'yolo',
        'precision': 'fp16',
        'shapes': [[640, 640], [384, 640], [640, 384]],
        'max_batch': 32,
        'opt_batch': 16,
    }

This script never derives a shape, a batch size or a precision: the line is the one source of truth. For each
line it finds the engine of ``<models>/<model>/<version>/trt/<key>/`` that may serve it
(``engine_key.verdict``: same weights, same TensorRT build, same card, same precision, profiles that cover the
shapes) and builds the engine only when there is none (or ``--rebuild``):

1. the pinned checkpoint of the model's recipe (``model_sources.py``), whose SHA-256 must be the one
   ``model.json`` records, is exported to ONNX and cut at the network's end (``sources/<family>.py``), and the cut
   graph is proved to carry ``model.safetensors``' weights;
2. FP16: ModelOpt AutoCast bakes the mixed precision into the graph on the calibration photos
   (``keep_io_types``, nodes whose values exceed ``data_max`` stay FP32); FP32: the graph as it is (TensorRT runs
   FP32 layers on TF32 tensor cores unless ``--strict-fp32`` clears the flag, which only the parity tier uses);
3. the ``uint8`` input prefix (``uint8_input.py``), then the TensorRT build: one optimisation profile per input
   shape (batch ``1`` to ``max_batch``), a persistent timing cache per compute capability and TensorRT version;
4. ``engine.plan`` and ``engine.json`` are written into a scratch folder and moved to ``trt/<key>/`` in one
   rename, so a reader sees a whole engine or none.

``--check`` only reports. ``--prune`` removes what is not current afterwards: scratch folders, engines of other
weights or another TensorRT build, older duplicates; engines of another card are kept (two cards on one host live
side by side) unless ``--drop-other-cards`` names them. Each engine's status is one JSON line on stdout. Exit 0
when every needed engine is current (or built), 1 otherwise.

Docs read: TensorRT 11.5 Python API (``Builder.create_network``, ``OnnxParser.parse_from_file``,
``IBuilderConfig.set_memory_pool_limit`` / ``builder_optimization_level`` / ``clear_flag(BuilderFlag.TF32)`` /
``add_optimization_profile`` / ``create_timing_cache`` / ``set_timing_cache``, ``Builder.build_serialized_network``,
``ICudaEngine.get_device_memory_size_for_profile_v2`` / ``get_engine_stat(EngineStat.TOTAL_WEIGHTS_SIZE)``;
TensorRT 11 networks are always strongly typed, so reduced precision is baked into the ONNX);
ModelOpt 0.48.0 ``modelopt.onnx.autocast.convert_to_mixed_precision`` (guide "AutoCast (ONNX)": ``data_max``
default 512, ``init_max`` default 65504, ``keep_io_types``, ``calibration_data`` an NPZ file); NVML through
``nvidia-ml-py`` (``nvmlDeviceGetName``, ``nvmlDeviceGetCudaComputeCapability``). The recipe is v0.7.0's
``yolo_trt_build`` module at git tag v0.7.0 (AutoCast bake, then the ``uint8`` prefix, then one bounded
profile), which the detector study also used (``build_fused_engine``), with the ONNX cut at the head and the profiles of plan 09.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the repository root: src/
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # export/: weights, trt, model_sources

import numpy as np
import onnx
from weights import common

from src.utils.atomic_write import atomic_write_bytes
from trt import engine_key as ek, uint8_input
from trt.calibration import CalibrationError, calibration_files, calibration_sha256, load_bgr
from trt.onnx_cut import CutError
from trt.sources import yolo as yolo_source


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from types import ModuleType

logger = logging.getLogger(__name__)

DEFAULT_MODELS_DIR = Path('/app/models')
DEFAULT_SOURCE_DIR = Path('/app/pytorch_models')
DEFAULT_CACHE_DIR = Path('/app/cache')
TIMING_DIR = 'tensorrt_timing'
TRT_DIR = 'trt'
SCRATCH_PREFIX = '.tmp-'
ASIDE_PREFIX = '.old-'
OPTIMIZATION_LEVEL = (
    3  # TensorRT's documented default, written down so the key does not move with a library default
)
WORKSPACE_BYTES = 4 << 30  # the v0.7.0 default target (``trt_build_settings``)
AUTOCAST_DATA_MAX = (
    512  # ModelOpt's default; the cut puts the pixel-space box arithmetic outside the graph
)
AUTOCAST_INIT_MAX = 65504
PRECISIONS = ('fp16', 'fp32')
#: A family's module: ``prepare(folder, checkpoint, work)`` and ``calibration_input(photos, size)``.
SOURCES: dict[str, ModuleType] = {yolo_source.FAMILY: yolo_source}


class BuildError(Exception):
    """An engine could not be built: a bad request, a missing source, a failed bake or build."""


@dataclass(frozen=True)
class Needed:
    """One engine the frame engine's settings need."""

    model: str
    version: int
    family: str
    precision: str
    shapes: tuple[tuple[int, int], ...]
    max_batch: int
    opt_batch: int

    @classmethod
    def parse(cls, line: str) -> Needed:
        try:
            raw = json.loads(line)
            needed = cls(
                model=str(raw['model']),
                version=int(raw['version']),
                family=str(raw['family']),
                precision=str(raw['precision']),
                shapes=tuple((int(h), int(w)) for h, w in raw['shapes']),
                max_batch=int(raw['max_batch']),
                opt_batch=int(raw['opt_batch']),
            )
        except (ValueError, KeyError, TypeError) as exc:
            raise BuildError(f'not an engine request: {line.strip()!r}: {exc!r}') from exc
        needed.validate()
        return needed

    def validate(self) -> None:
        if self.precision not in PRECISIONS:
            raise BuildError(
                f'{self.model}: precision {self.precision!r} is not one of {PRECISIONS}'
            )
        if not self.shapes or any(h < 1 or w < 1 for h, w in self.shapes):
            raise BuildError(f'{self.model}: shapes {self.shapes} are not positive')
        if len(set(self.shapes)) != len(self.shapes):
            raise BuildError(f'{self.model}: a shape is listed twice: {self.shapes}')
        if not 1 <= self.opt_batch <= self.max_batch:
            raise BuildError(f'{self.model}: needs 1 <= opt_batch <= max_batch')
        if self.family not in SOURCES:
            raise BuildError(f'{self.model}: no engine build for family {self.family!r}')


def parse_needed(text: str) -> list[Needed]:
    return [Needed.parse(line) for line in text.splitlines() if line.strip()]


@dataclass(frozen=True)
class Profile:
    """One optimisation profile: a fixed input shape and a batch range."""

    shape: tuple[int, int]
    min_batch: int
    opt_batch: int
    max_batch: int


@dataclass(frozen=True)
class Built:
    """What a TensorRT build reports about the plan it made."""

    plan: bytes
    inputs: list[ek.IoTensor]
    outputs: list[ek.IoTensor]
    device_memory_bytes: list[int]
    weights_bytes: int
    #: per profile, each output's shape with the input at its largest batch (``-1`` only if TensorRT cannot resolve)
    resolved: list[dict[str, list[int]]]


class Backend(Protocol):
    """TensorRT and ModelOpt (the real one imports them here, a test's does not)."""

    def trt_version(self) -> str: ...

    def card(self) -> tuple[str, str]:
        """``(compute capability, name)`` of the card the engine is built on."""
        ...

    def bake_fp16(
        self,
        onnx_in: Path,
        onnx_out: Path,
        calibration: dict[str, np.ndarray],
        autocast: ek.Autocast,
    ) -> None: ...

    def build(
        self,
        onnx_path: Path,
        profiles: Sequence[Profile],
        *,
        tf32: bool,
        optimization_level: int,
        timing_cache: Path,
    ) -> Built: ...


@dataclass(frozen=True)
class Context:
    models_dir: Path
    source_dir: Path
    cache_dir: Path
    calibration_dir: Path | None
    autocast: ek.Autocast
    tf32: bool = True
    gpu_index: int = 0

    def trt_dir(self, needed: Needed) -> Path:
        return self.models_dir / needed.model / str(needed.version) / TRT_DIR


# ------------------------------------------------------------------------------------- the request


def tool_digest() -> str:
    """SHA-256 of the build recipe: the text of every ``export/trt/**/*.py`` (so a changed recipe makes every
    engine stale; the export image carries no git history to name it by commit)."""
    digest = hashlib.sha256()
    root = Path(__file__).resolve().parent
    for path in sorted(root.rglob('*.py')):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b'\0')
        digest.update(path.read_bytes())
        digest.update(b'\0')
    return digest.hexdigest()


def expected_for(
    needed: Needed, folder: Path, backend: Backend, *, tf32: bool = True
) -> ek.Expected:
    """What the loaded model, the library and the card ask of an engine for ``needed``."""
    manifest = common.require_loadable(folder)
    capability, name = backend.card()
    return ek.Expected(
        model=needed.model,
        version=needed.version,
        source_sha256=manifest.source.sha256,
        model_json_sha256=ek.sha256_file(folder / common.MANIFEST_FILE),
        safetensors_sha256=manifest.file.sha256,
        trt_version=backend.trt_version(),
        compute_capability=capability,
        card_name=name,
        precision=needed.precision,
        shapes=needed.shapes,
        max_batch=needed.max_batch,
        tf32=tf32,
    )


def source_checkpoint(model: str, source_dir: Path, source_sha256: str) -> Path:
    """The pinned checkpoint of ``model``'s recipe in ``source_dir``; its SHA-256 must be ``model.json``'s."""
    import model_sources

    recipe = model_sources.recipe_of(model)
    if recipe is None:
        raise BuildError(f'{model}: no recipe names its source')
    if recipe.supplied:
        found = [p for n in recipe.supplied if (p := source_dir / recipe.models[0] / n).is_file()]
    else:
        found = [p for p in (source_dir / recipe.sources[0].name,) if p.is_file()]
    if not found:
        raise BuildError(
            f'{model}: the source checkpoint is not in {source_dir}; run the weights step'
        )
    actual = ek.sha256_file(found[0])
    if actual != source_sha256:
        raise BuildError(
            f'{found[0]}: SHA-256 {actual} is not the {source_sha256} that model.json was converted from'
        )
    return found[0]


# --------------------------------------------------------------------------------------- building


def _profiles(needed: Needed) -> list[Profile]:
    return [Profile(shape, 1, needed.opt_batch, needed.max_batch) for shape in needed.shapes]


class PreparedCache:
    """The cut and proved graph of each model, made once for every precision built from it (the export, the
    cut and the identity proof cost minutes; the FP16 and the FP32 engine need the same graph)."""

    def __init__(self) -> None:
        self._items: dict[tuple[str, int], tuple[Path, Any]] = {}

    def get(self, needed: Needed, trt_dir: Path, make: Callable[[Path], Any]) -> Any:
        key = (needed.model, needed.version)
        if key not in self._items:
            root = Path(tempfile.mkdtemp(dir=trt_dir, prefix=f'{SCRATCH_PREFIX}prepared-'))
            try:
                self._items[key] = (root, make(root))
            except BaseException:
                shutil.rmtree(root, ignore_errors=True)
                raise
        return self._items[key][1]

    def close(self) -> None:
        for root, _ in self._items.values():
            shutil.rmtree(root, ignore_errors=True)
        self._items.clear()


def build_one(
    needed: Needed, ctx: Context, backend: Backend, cache: PreparedCache | None = None
) -> Path:
    """Build the engine of ``needed`` and move it to ``trt/<key>/``; returns the folder.

    Raises:
        BuildError: A source, a cut, a bake or the TensorRT build failed (nothing is left behind).
    """
    folder = ctx.models_dir / needed.model / str(needed.version)
    try:
        want = expected_for(needed, folder, backend, tf32=ctx.tf32)
    except (common.VerificationError, OSError) as exc:
        raise BuildError(f'{needed.model}: the weights are not loadable: {exc}') from exc
    source = SOURCES[needed.family]
    checkpoint = source_checkpoint(needed.model, ctx.source_dir, want.source_sha256)
    trt_dir = ctx.trt_dir(needed)
    trt_dir.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=trt_dir, prefix=SCRATCH_PREFIX))
    own = cache or PreparedCache()
    try:
        scratch = work / 'scratch'
        scratch.mkdir()
        prepared = own.get(needed, trt_dir, lambda root: source.prepare(folder, checkpoint, root))
        typed, calibration = prepared.onnx_path, None
        if needed.precision == 'fp16':
            files = calibration_files(ctx.calibration_dir)
            calibration = calibration_sha256(files)
            typed = scratch / 'cut.fp16.onnx'
            data = source.calibration_input(load_bgr(files), prepared.size)
            backend.bake_fp16(prepared.onnx_path, typed, {prepared.input_name: data}, ctx.autocast)
        engine_onnx = uint8_input.add_prefix(typed, scratch / 'engine.onnx')
        timing = ctx.cache_dir / TIMING_DIR / f'{want.compute_capability}_{want.trt_version}.cache'
        built = backend.build(
            engine_onnx,
            _profiles(needed),
            tf32=ctx.tf32,
            optimization_level=OPTIMIZATION_LEVEL,
            timing_cache=timing,
        )
        engine = _engine_json(needed, want, prepared, built, calibration, ctx)
        shutil.rmtree(scratch)
        (work / ek.ENGINE_PLAN).write_bytes(built.plan)
        (work / ek.ENGINE_JSON).write_text(ek.render(engine), encoding='utf-8')
        return place(work, trt_dir, ek.key_name(engine))
    finally:
        shutil.rmtree(work, ignore_errors=True)
        if cache is None:
            own.close()


def _free_dims(needed: Needed, built: Built) -> list[ek.IoTensor]:
    """The outputs with ``-1`` on every axis that is not the same in all profiles, after checking that TensorRT
    resolves each output at each profile to a map the input divides into by one stride (an output that kept the
    spatial size of another profile means the graph has a size baked in)."""
    outputs = []
    for out in built.outputs:
        shapes = [r[out.name] for r in built.resolved]
        for (height, width), shape in zip(needed.shapes, shapes, strict=True):
            if (
                shape[0] != needed.max_batch
                or min(shape) < 1
                or height % shape[2]
                or width % shape[3]
                or height // shape[2] != width // shape[3]
            ):
                raise BuildError(
                    f'{needed.model}: {out.name} resolves to {shape} at {height}x{width}, batch {needed.max_batch}'
                )
        free = [d if all(s[i] == d for s in shapes) else -1 for i, d in enumerate(shapes[0])]
        outputs.append(ek.IoTensor(name=out.name, dtype=out.dtype, shape=[-1, *free[1:]]))
    return outputs


def _engine_json(
    needed: Needed,
    want: ek.Expected,
    prepared: Any,
    built: Built,
    calibration: str | None,
    ctx: Context,
) -> ek.EngineJson:
    cut_names = [c.tensor for c in prepared.cut]
    if [o.name for o in built.outputs] != cut_names:
        raise BuildError(
            f'{needed.model}: the engine outputs {[o.name for o in built.outputs]} are not the cut {cut_names}'
        )
    if len(built.device_memory_bytes) != len(needed.shapes) or len(built.resolved) != len(
        needed.shapes
    ):
        raise BuildError(
            f'{needed.model}: the engine has {len(built.device_memory_bytes)} profiles'
        )
    outputs = _free_dims(needed, built)
    fp16 = needed.precision == 'fp16'
    return ek.EngineJson(
        model=needed.model,
        version=needed.version,
        family=needed.family,
        source_sha256=want.source_sha256,
        onnx_sha256=prepared.onnx_sha256,
        model_json_sha256=want.model_json_sha256,
        safetensors_sha256=want.safetensors_sha256,
        trt=ek.Trt(version=want.trt_version),
        card=ek.Card(compute_capability=want.compute_capability, name=want.card_name),
        build=ek.Build(
            precision=needed.precision,
            tf32=ctx.tf32,
            autocast=ctx.autocast if fp16 else None,
            optimization_level=OPTIMIZATION_LEVEL,
            calibration_sha256=calibration,
            tool=tool_digest(),
        ),
        io=ek.Io(inputs=built.inputs, outputs=outputs),
        cut=[
            ek.CutEntry(tensor=c.tensor, buffer=c.buffer, shape=list(c.shape), dtype=c.dtype)
            for c in prepared.cut
        ],
        profiles=[
            ek.Profile(
                shape=list(p.shape),
                min=p.min_batch,
                opt=p.opt_batch,
                max=p.max_batch,
                device_memory_bytes=memory,
            )
            for p, memory in zip(_profiles(needed), built.device_memory_bytes, strict=True)
        ],
        plan_sha256=hashlib.sha256(built.plan).hexdigest(),
        plan_bytes=len(built.plan),
        weights_bytes=built.weights_bytes,
    )


def place(work: Path, trt_dir: Path, key: str) -> Path:
    """Move the finished scratch folder to ``trt_dir/key`` in one rename; the engine already there (the same key)
    is moved aside first and removed after, so a reader finds a whole engine or none."""
    for name in (ek.ENGINE_JSON, ek.ENGINE_PLAN):
        with (work / name).open('rb') as handle:
            os.fsync(handle.fileno())
    target = trt_dir / key
    aside = None
    if target.exists():
        aside = trt_dir / f'{ASIDE_PREFIX}{key}-{os.getpid()}'
        target.rename(aside)
    work.rename(target)
    if aside is not None:
        shutil.rmtree(aside, ignore_errors=True)
    return target


def prune(
    trt_dir: Path, wanted: Sequence[ek.Expected], *, drop_other_cards: bool = False
) -> list[Path]:
    """Remove what no ``wanted`` engine needs: scratch folders, engines of other weights or TensorRT builds,
    broken folders and older duplicates. An engine of another card is kept (``drop_other_cards`` removes it)."""
    if not trt_dir.is_dir():
        return []
    newest = {ek.verdict(trt_dir, w).current for w in wanted} - {None}
    removed = []
    for folder in sorted(trt_dir.iterdir()):
        if folder in newest or not folder.is_dir():
            continue
        if (
            not folder.name.startswith('.')
            and not drop_other_cards
            and _other_card_only(folder, wanted)
        ):
            continue
        shutil.rmtree(folder, ignore_errors=True)
        removed.append(folder)
    return removed


def _other_card_only(folder: Path, wanted: Sequence[ek.Expected]) -> bool:
    """The engine is whole and matches a wanted engine in everything but the card."""
    for w in wanted:
        try:
            ek.check_engine(folder, w)
        except ek.EngineRefusalError as refusal:
            if refusal.field in ('card.compute_capability', 'card.name'):
                return True
    return False


# ------------------------------------------------------------------------------ the real backend


class TensorRtBackend:
    """TensorRT 11.5 and ModelOpt 0.48, imported when used."""

    def __init__(self, gpu_index: int = 0) -> None:
        self.gpu_index = gpu_index

    def trt_version(self) -> str:
        import tensorrt as trt

        return str(trt.__version__)

    def card(self) -> tuple[str, str]:
        import pynvml

        pynvml.nvmlInit()
        try:
            visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')[0].strip()
            if visible.startswith(('GPU-', 'MIG-')):
                handle = pynvml.nvmlDeviceGetHandleByUUID(visible)
            else:
                handle = pynvml.nvmlDeviceGetHandleByIndex(
                    int(visible) if visible else self.gpu_index
                )
            name = pynvml.nvmlDeviceGetName(handle)
            major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
        finally:
            pynvml.nvmlShutdown()
        return f'{major}.{minor}', name.decode() if isinstance(name, bytes) else str(name)

    def bake_fp16(
        self,
        onnx_in: Path,
        onnx_out: Path,
        calibration: dict[str, np.ndarray],
        autocast: ek.Autocast,
    ) -> None:
        from modelopt.onnx import autocast as modelopt_autocast

        with tempfile.TemporaryDirectory(prefix='autocast-') as scratch:
            data = Path(scratch) / 'calibration.npz'
            arrays: dict[str, Any] = dict(calibration)
            np.savez(data, **arrays)
            mixed = modelopt_autocast.convert_to_mixed_precision(
                str(onnx_in),
                low_precision_type='fp16',
                nodes_to_exclude=list(autocast.nodes_to_exclude),
                data_max=float(autocast.data_max),
                init_max=float(autocast.init_max),
                keep_io_types=True,
                calibration_data=str(data),
                providers=['cpu'],
            )
        onnx.save(mixed, str(onnx_out))

    def build(
        self,
        onnx_path: Path,
        profiles: Sequence[Profile],
        *,
        tf32: bool,
        optimization_level: int,
        timing_cache: Path,
    ) -> Built:
        import tensorrt as trt

        trt_logger = trt.Logger(trt.Logger.INFO)
        builder = trt.Builder(trt_logger)
        network = builder.create_network(0)  # TensorRT 11: every network is strongly typed
        parser = trt.OnnxParser(network, trt_logger)
        if not parser.parse_from_file(str(onnx_path)):
            errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise BuildError(f'{onnx_path}: TensorRT cannot parse the graph: {errors}')
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, WORKSPACE_BYTES)
        config.builder_optimization_level = optimization_level
        logger.info('TensorRT optimization level %d', config.builder_optimization_level)
        if not tf32:
            config.clear_flag(trt.BuilderFlag.TF32)
        name = network.get_input(0).name
        for p in profiles:
            profile = builder.create_optimization_profile()
            side = (3, *p.shape)
            profile.set_shape(
                name, (p.min_batch, *side), (p.opt_batch, *side), (p.max_batch, *side)
            )
            config.add_optimization_profile(profile)
        cache = config.create_timing_cache(
            timing_cache.read_bytes() if timing_cache.is_file() else b''
        )
        config.set_timing_cache(cache, False)
        logger.info('building a TensorRT engine from %s (this takes minutes)', onnx_path.name)
        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise BuildError(f'{onnx_path}: the TensorRT build returned no plan')
        atomic_write_bytes(timing_cache, bytes(cache.serialize()))
        plan = bytes(serialized)
        return self._facts(trt, trt_logger, plan, profiles)

    @staticmethod
    def _facts(trt: Any, trt_logger: Any, plan: bytes, profiles: Sequence[Profile]) -> Built:
        engine = trt.Runtime(trt_logger).deserialize_cuda_engine(plan)
        if engine is None:
            raise BuildError('TensorRT cannot deserialize the plan it just built')
        io: dict[bool, list[ek.IoTensor]] = {True: [], False: []}
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            dtype = np.dtype(trt.nptype(engine.get_tensor_dtype(name))).name
            shape = [int(d) for d in engine.get_tensor_shape(name)]
            is_input = engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
            io[is_input].append(ek.IoTensor(name=name, dtype=dtype, shape=shape))
        return Built(
            plan=plan,
            inputs=io[True],
            outputs=io[False],
            device_memory_bytes=[
                int(engine.get_device_memory_size_for_profile_v2(i)) for i in range(len(profiles))
            ],
            weights_bytes=int(engine.get_engine_stat(trt.EngineStat.TOTAL_WEIGHTS_SIZE)),
            resolved=_resolve_profiles(trt, engine, profiles, [o.name for o in io[False]]),
        )


def _resolve_profiles(
    trt: Any, engine: Any, profiles: Sequence[Profile], outputs: Sequence[str]
) -> list[dict[str, list[int]]]:
    context = engine.create_execution_context()
    if context is None:
        raise BuildError('TensorRT cannot create an execution context for the plan it just built')
    name = next(
        engine.get_tensor_name(i)
        for i in range(engine.num_io_tensors)
        if engine.get_tensor_mode(engine.get_tensor_name(i)) == trt.TensorIOMode.INPUT
    )
    found = []
    for index, p in enumerate(profiles):
        if not context.set_optimization_profile_async(index, 0):
            raise BuildError(f'TensorRT refuses profile {index}')
        if not context.set_input_shape(name, (p.max_batch, 3, *p.shape)):
            raise BuildError(
                f'TensorRT refuses {p.shape} at batch {p.max_batch} in profile {index}'
            )
        found.append({o: [int(d) for d in context.get_tensor_shape(o)] for o in outputs})
    return found


# ----------------------------------------------------------------------------------------- the CLI


def run(
    needed: Sequence[Needed],
    ctx: Context,
    backend: Backend,
    *,
    check_only: bool = False,
    rebuild: bool = False,
    prune_after: bool = False,
    drop_other_cards: bool = False,
) -> tuple[list[dict[str, str]], bool]:
    """Every engine's status line and whether all are current or built."""
    lines: list[dict[str, str]] = []
    whole = True
    cache = PreparedCache()
    groups: dict[Path, list[ek.Expected]] = {}
    for item in needed:
        trt_dir = ctx.trt_dir(item)
        line = {'model': item.model, 'precision': item.precision}
        try:
            want = expected_for(
                item, ctx.models_dir / item.model / str(item.version), backend, tf32=ctx.tf32
            )
            groups.setdefault(trt_dir, []).append(want)
            found = ek.verdict(trt_dir, want)
            if found.current is not None and not rebuild:
                lines.append({**line, 'status': 'current', 'key': found.current.name})
                continue
            if check_only:
                refusal = found.refusal
                status = refusal.status if refusal else 'missing'
                reason = str(refusal) if refusal else 'no engine'
                lines.append({**line, 'status': status, 'reason': reason})
                whole = False
                continue
            done = build_one(item, ctx, backend, cache)
            lines.append({**line, 'status': 'built', 'key': done.name})
        except (
            BuildError,
            CutError,
            CalibrationError,
            common.VerificationError,
            OSError,
            ValueError,
        ) as exc:
            logger.error('%s %s: %s', item.model, item.precision, exc)
            lines.append({**line, 'status': 'failed', 'reason': str(exc)})
            whole = False
    cache.close()
    if prune_after and not check_only:
        for trt_dir, wanted in groups.items():
            lines.extend(
                {'status': 'pruned', 'path': str(gone)}
                for gone in prune(trt_dir, wanted, drop_other_cards=drop_other_cards)
            )
    return lines, whole


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split('\n', maxsplit=1)[0])
    parser.add_argument(
        '--needed', required=True, help="JSON-lines file of the engines needed ('-' is stdin)"
    )
    parser.add_argument('--models-dir', type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument('--source-dir', type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument(
        '--cache-dir', type=Path, default=DEFAULT_CACHE_DIR, help='holds tensorrt_timing/'
    )
    parser.add_argument(
        '--calibration-dir',
        type=Path,
        help='public photos for the FP16 bake (default: the bundled two)',
    )
    parser.add_argument('--gpu-index', type=int, default=0)
    parser.add_argument(
        '--rebuild', action='store_true', help='build even when a current engine exists'
    )
    parser.add_argument(
        '--check', action='store_true', help='report only; exit 1 unless every engine is current'
    )
    parser.add_argument(
        '--prune', action='store_true', help='remove what no needed engine uses, after the builds'
    )
    parser.add_argument(
        '--drop-other-cards',
        action='store_true',
        help='with --prune: also remove engines of other cards',
    )
    parser.add_argument(
        '--strict-fp32', action='store_true', help='clear TF32 (the parity tier; never installed)'
    )
    parser.add_argument('--data-max', type=int, default=AUTOCAST_DATA_MAX, help='AutoCast data_max')
    parser.add_argument(
        '--data-max-reason', default='default', help='why data_max is not the default (recorded)'
    )
    return parser


def main(argv: Sequence[str] | None = None, backend: Backend | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)-8s | %(message)s')
    if (args.data_max == AUTOCAST_DATA_MAX) != (args.data_max_reason == 'default'):
        sys.stderr.write('--data-max and --data-max-reason go together\n')
        return 2
    os.environ.setdefault('YOLO_AUTOINSTALL', 'False')
    text = sys.stdin.read() if args.needed == '-' else Path(args.needed).read_text(encoding='utf-8')
    try:
        needed = parse_needed(text)
    except BuildError as exc:
        sys.stderr.write(f'{exc}\n')
        return 2
    if args.strict_fp32 and any(n.precision != 'fp32' for n in needed):
        sys.stderr.write('--strict-fp32 builds only fp32 engines\n')
        return 2
    ctx = Context(
        models_dir=args.models_dir,
        source_dir=args.source_dir,
        cache_dir=args.cache_dir,
        calibration_dir=args.calibration_dir,
        autocast=ek.Autocast(
            data_max=args.data_max,
            init_max=AUTOCAST_INIT_MAX,
            nodes_to_exclude=[],
            reason=args.data_max_reason,
        ),
        tf32=not args.strict_fp32,
        gpu_index=args.gpu_index,
    )
    lines, whole = run(
        needed,
        ctx,
        backend or TensorRtBackend(args.gpu_index),
        check_only=args.check,
        rebuild=args.rebuild,
        prune_after=args.prune,
        drop_other_cards=args.drop_other_cards,
    )
    for line in lines:
        sys.stdout.write(json.dumps(line) + '\n')
    return 0 if whole else 1


if __name__ == '__main__':
    with contextlib.suppress(BrokenPipeError):
        sys.exit(main())
