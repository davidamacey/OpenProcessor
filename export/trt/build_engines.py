"""Build the TensorRT engines an install needs, and keep the folder of engines honest.

    python export/trt/build_engines.py --needed needed.jsonl --models-dir /app/models

``needed.jsonl`` is the frame engine's answer to "which engines do my settings need" (plan 09 section 4.3), one
JSON object per line::

    {
        'model': 'yolo26_small_trt',
        'version': 1,
        'family': 'yolo',
        'precision': 'fp16',
        'profiles': [
            {'min': [640, 640], 'opt': [640, 640], 'max': [640, 640]},
            {'min': [384, 640], 'opt': [384, 640], 'max': [384, 640]},
            {'min': [640, 384], 'opt': [640, 384], 'max': [640, 384]},
        ],
        'max_batch': 32,
        'opt_batch': 16,
        'required': False,
    }

A profile is a range of input shapes, ``min <= opt <= max`` on each axis (``[height, width]``); a fixed shape is the
range with the three equal. The PP-OCR networks ask for one wide range each (plan 29).

This script never derives a shape, a batch size or a precision: the line is the one source of truth. For each
line it finds the engine of ``<models>/<model>/<version>/trt/<key>/`` that may serve it
(``engine_key.verdict``: same weights, same TensorRT build, same card, same precision, profiles that cover the
shapes) and builds the engine only when there is none (or ``--rebuild``):

1. the source checkpoint, whose SHA-256 must be the one ``model.json`` records, is exported to ONNX and cut at the
   network's end (``sources/<family>.py``), and the cut graph is proved to carry ``model.safetensors``' weights. A
   product model's source is the pinned checkpoint of its recipe (``model_sources.py``); a model a person made on
   this install (a promote, an upload, the 0.8.0 upgrade of a 0.7.0 one) keeps its own beside its weights
   (``<version>/source.pt`` or ``source.onnx``, ``src/services/models/model_folder.py``), so it is built by the
   same steps, into the same engine record, on the same card;
2. FP16: ModelOpt AutoCast bakes the mixed precision into the graph on the calibration photos
   (``keep_io_types``, nodes whose values exceed ``data_max`` stay FP32); FP32: the graph as it is (TensorRT runs
   FP32 layers on TF32 tensor cores unless ``--strict-fp32`` clears the flag, which only the parity tier uses);
3. the ``uint8`` input prefix (``uint8_input.py``), then the TensorRT build: one optimisation profile per input
   range (batch ``1`` to ``max_batch``), a persistent timing cache per compute capability and TensorRT version;
4. ``engine.plan`` and ``engine.json`` are written into a scratch folder and moved to ``trt/<key>/`` in one
   rename, so a reader sees a whole engine or none.

``required`` is true when the settings name ``tensorrt`` for the family (the engine refuses the model without the
engine). An engine that fails is a ``failed`` line with the model, the precision and the reason, and the next engine
is still built. The run fails (exit 1) when a product model's engine failed, or an engine a person's model requires;
a person's model whose engine ``auto`` only prefers stays served on ``rust``, so its ``failed`` line does not fail the
run (the installer shows it as a warning). A person's model whose source is gone fails with the reason and what
makes it again (promote the run again, upload it again).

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
import re
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import onnx

from src.utils.http_download import sha256_file


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the repository root: src/
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # export/: weights, trt, model_sources

from weights import common

from src.services.models import model_folder
from src.utils.atomic_write import atomic_write_bytes
from trt import engine_key as ek, uint8_input
from trt.backend import Backend, BuildError, Built, Profile, TensorRtBackend, select_gpu
from trt.calibration import calibration_files, calibration_sha256, load_bgr
from trt.sources import (
    faces as faces_source,
    mobileclip as mobileclip_source,
    pe as pe_source,
    plate as reader_source,
    ppocr as ppocr_source,
    yolo as yolo_source,
)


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
SCRATCH_GRACE_S = 30 * 60  # a scratch folder younger than this is never pruned
_SCRATCH_OWNER = re.compile(r'^\.(?:tmp|old)-(\d+)-(\d+)-')
OPTIMIZATION_LEVEL = (
    3  # TensorRT's documented default, written down so the key does not move with a library default
)
AUTOCAST_DATA_MAX = (
    512  # ModelOpt's default; the cut puts the pixel-space box arithmetic outside the graph
)
AUTOCAST_INIT_MAX = 65504
PRECISIONS = ('fp16', 'fp32')
#: A family's module: ``prepare(folder, checkpoint, work, shapes)``, ``calibration_input(photos, prepared)`` (the
#: photos as ``v / 255`` planes in the network's channel order; absent for a family whose ``prepare`` returns a
#: ``calibrate``, which makes the data in the graph's own input domain) and ``output_rows(prepared, output, shape)``
#: (the rows an engine output has at an input shape).
SOURCES: dict[str, ModuleType] = {
    m.FAMILY: m
    for m in (
        yolo_source,
        faces_source,
        pe_source,
        mobileclip_source,
        ppocr_source,
        reader_source,
    )
}


@dataclass(frozen=True)
class Needed:
    """One engine the frame engine's settings need."""

    model: str
    version: int
    family: str
    precision: str
    profiles: tuple[ek.ShapeRange, ...]
    max_batch: int
    opt_batch: int
    required: bool = False

    @property
    def opt_shapes(self) -> tuple[tuple[int, int], ...]:
        """The shape each profile is tuned for: what the sources prepare the graph and the calibration at."""
        return tuple(r.opt for r in self.profiles)

    @classmethod
    def parse(cls, line: str) -> Needed:
        """One request line. The refusal text is built here, the same words the Rust reader uses:
        ``not JSON``, ``duplicate key <k>``, ``non-finite number at <path>``, ``wrong type at <path>``,
        ``missing field <path>``, ``unknown field <path>``, ``invalid value at <path>``. Numbers are JSON
        integers: ``1.0``, ``"1"`` and ``true`` are not."""
        try:
            raw = ek.loads_strict(line)
        except ek.JsonRefusedError as exc:
            raise BuildError(str(exc)) from None
        if not isinstance(raw, dict):
            raise BuildError('wrong type at $')
        for key in raw:
            if key not in REQUEST_FIELDS:
                raise BuildError(f'unknown field {key}')
        for key in REQUEST_FIELDS:
            if key not in raw:
                raise BuildError(f'missing field {key}')
        text = {k: _string(raw, k) for k in ('model', 'family', 'precision')}
        whole = {k: _whole(raw[k], k) for k in ('version', 'max_batch', 'opt_batch')}
        if type(raw['required']) is not bool:
            raise BuildError('wrong type at required')
        profiles = _parse_profiles(raw['profiles'])
        needed = cls(
            model=text['model'],
            version=whole['version'],
            family=text['family'],
            precision=text['precision'],
            profiles=profiles,
            max_batch=whole['max_batch'],
            opt_batch=whole['opt_batch'],
            required=bool(raw['required']),
        )
        needed.validate()
        return needed

    def validate(self) -> None:
        bad = (
            ('model', not valid_model_name(self.model)),
            ('version', self.version < 1),
            ('family', self.family not in SOURCES),
            ('precision', self.precision not in PRECISIONS),
            ('max_batch', self.max_batch < 1),
            ('opt_batch', not 1 <= self.opt_batch <= max(self.max_batch, 1)),
        )
        for field, wrong in bad:
            if wrong:
                raise BuildError(f'invalid value at {field}')
        if len(set(self.profiles)) != len(self.profiles):
            raise BuildError('invalid value at profiles')


REQUEST_FIELDS = (
    'model',
    'version',
    'family',
    'precision',
    'profiles',
    'max_batch',
    'opt_batch',
    'required',
)
PROFILE_FIELDS = ('min', 'opt', 'max')
MAX_MODEL_NAME = 128


def valid_model_name(name: str) -> bool:
    """The repository's rule for a model name (``models/config.rs`` ``valid_name``): ASCII letters, digits,
    ``_``, ``-`` and ``.``, starting with a letter or digit, at most 128 bytes (so never a path)."""
    return (
        0 < len(name) <= MAX_MODEL_NAME
        and name[0].isascii()
        and name[0].isalnum()
        and all(c.isascii() and (c.isalnum() or c in '_-.') for c in name)
    )


def _string(raw: dict[str, Any], key: str) -> str:
    if not isinstance(raw[key], str):
        raise BuildError(f'wrong type at {key}')
    return str(raw[key])


def _whole(value: Any, path: str) -> int:
    if type(value) is not int:
        raise BuildError(f'wrong type at {path}')
    return int(value)


def _parse_profiles(value: Any) -> tuple[ek.ShapeRange, ...]:
    if not isinstance(value, list):
        raise BuildError('wrong type at profiles')
    out = []
    for index, entry in enumerate(value):
        out.append(_range(entry, f'profiles[{index}]'))
    if not out:
        raise BuildError('invalid value at profiles')
    return tuple(out)


def _range(entry: Any, where: str) -> ek.ShapeRange:
    if not isinstance(entry, dict):
        raise BuildError(f'wrong type at {where}')
    for key in entry:
        if key not in PROFILE_FIELDS:
            raise BuildError(f'unknown field {where}.{key}')
    for key in PROFILE_FIELDS:
        if key not in entry:
            raise BuildError(f'missing field {where}.{key}')
    low, mid, high = (_shape(entry[key], f'{where}.{key}') for key in PROFILE_FIELDS)
    if not all(lo <= m <= hi for lo, m, hi in zip(low, mid, high, strict=True)):
        raise BuildError(f'invalid value at {where}')
    return ek.ShapeRange(low, mid, high)


def _shape(pair: Any, where: str) -> tuple[int, int]:
    if not isinstance(pair, list):
        raise BuildError(f'wrong type at {where}')
    if len(pair) != 2:
        raise BuildError(f'invalid value at {where}')
    height, width = (_whole(v, f'{where}[{i}]') for i, v in enumerate(pair))
    if height < 1 or width < 1:
        raise BuildError(f'invalid value at {where}')
    return (height, width)


def parse_needed(text: str) -> list[Needed]:
    return [Needed.parse(line) for line in text.splitlines() if line.strip()]


@dataclass(frozen=True)
class Context:
    models_dir: Path
    source_dir: Path
    cache_dir: Path
    calibration_dir: Path | None
    autocast: ek.Autocast
    tf32: bool = True

    def trt_dir(self, needed: Needed) -> Path:
        return self.models_dir / needed.model / str(needed.version) / TRT_DIR


def autocast_for(needed: Needed, ctx: Context) -> ek.Autocast:
    """The AutoCast setting an FP16 engine of ``needed`` is baked with: the install's, plus the nodes the family's
    module keeps in FP32 (``AUTOCAST_EXCLUDE``, regular expressions; ``AUTOCAST_EXCLUDE_WHY`` is recorded as the
    reason). A family without the attributes gets the install's setting itself."""
    source = SOURCES[needed.family]
    patterns = tuple(getattr(source, 'AUTOCAST_EXCLUDE', ()))
    if not patterns:
        return ctx.autocast
    why = str(source.AUTOCAST_EXCLUDE_WHY)
    base = ctx.autocast
    return ek.Autocast(
        data_max=base.data_max,
        init_max=base.init_max,
        nodes_to_exclude=[*base.nodes_to_exclude, *patterns],
        reason=why if base.reason == 'default' else f'{base.reason}; {why}',
    )


# ------------------------------------------------------------------------------------- the request


def tool_digest() -> str:
    """SHA-256 of the text of every ``export/trt/**/*.py``: provenance written to ``engine.json`` (``build.tool``,
    the export image carries no git history to name the recipe by commit). It is neither keyed nor checked: an
    engine goes stale on a change of what a plan is only through ``engine_key.RECIPE_VERSION``."""
    digest = hashlib.sha256()
    root = Path(__file__).resolve().parent
    for path in sorted(root.rglob('*.py')):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b'\0')
        digest.update(path.read_bytes())
        digest.update(b'\0')
    return digest.hexdigest()


def calibration_of(needed: Needed, ctx: Context) -> str | None:
    """The digest of the calibration photos an FP16 engine of ``needed`` is baked on (``None`` for FP32)."""
    if needed.precision != 'fp16':
        return None
    return calibration_sha256(calibration_files(ctx.calibration_dir))


def expected_for(needed: Needed, folder: Path, backend: Backend, ctx: Context) -> ek.Expected:
    """What the loaded model, the library, the card and this install's settings ask of an engine for ``needed``."""
    manifest = common.require_loadable(folder)
    capability, name = backend.card()
    trt = backend.trt()
    fp16 = needed.precision == 'fp16'
    return ek.Expected(
        model=needed.model,
        version=needed.version,
        source_sha256=manifest.source.sha256,
        model_json_sha256=sha256_file(folder / common.MANIFEST_FILE),
        safetensors_sha256=manifest.file.sha256,
        trt_version=trt.version,
        trt_lib_version=trt.lib_version,
        trt_cuda=trt.cuda,
        compute_capability=capability,
        card_name=name,
        precision=needed.precision,
        profiles=needed.profiles,
        max_batch=needed.max_batch,
        tf32=ctx.tf32,
        autocast=autocast_for(needed, ctx) if fp16 else None,
        calibration_sha256=calibration_of(needed, ctx),
    )


# How a model a person made on this install is made again, by the source URL its converter recorded
# (export/promote_tasks.py, export/export_worker.py, export/convert_legacy.py).
REMAKE = (
    ('training-run:', 'promote the run again with "overwrite": true'),
    ('upload:', 'upload its weights again (POST /models/upload)'),
    ('upgrade:', 'upload its weights again (POST /models/upload) or promote its run again'),
)


def is_product_model(model: str) -> bool:
    """A model of the product's recipes (``model_sources.py``), as against one a person made on this install."""
    import model_sources

    return model_sources.recipe_of(model) is not None


def source_checkpoint(model: str, folder: Path, source_dir: Path, source_sha256: str) -> Path:
    """The source checkpoint of ``model`` (version folder ``folder``); its SHA-256 must be ``model.json``'s.

    A product model's is the pinned checkpoint of its recipe in ``source_dir``; a model a person made on this
    install keeps its own in ``folder`` (``source.pt`` or ``source.onnx``).

    Raises:
        BuildError: The checkpoint is not there (with what puts it back), or it is not the file converted.
    """
    import model_sources

    recipe = model_sources.recipe_of(model)
    if recipe is None:
        found = [p for p in (model_folder.kept_source(folder),) if p is not None]
        if not found:
            raise BuildError(_no_kept_source(model, folder))
    elif recipe.supplied:
        wanted = [source_dir / recipe.models[0] / n for n in recipe.supplied]
        found = [p for p in wanted if p.is_file()]
        if not found:
            raise BuildError(
                f'{model}: its weights are installed but its source file is gone, and the model is the '
                f"project's own and not published: put the one-class detector at {wanted[0]} (or "
                f'{wanted[1].name} beside it), then run `./openprocessor models install --only {model}`'
            )
    else:
        found = [p for p in (source_dir / recipe.sources[0].name,) if p.is_file()]
    if not found:
        raise BuildError(
            f'{model}: the source checkpoint is not in {source_dir}; run the weights step'
        )
    actual = sha256_file(found[0])
    if actual != source_sha256:
        raise BuildError(
            f'{found[0]}: SHA-256 {actual} is not the {source_sha256} that model.json was converted from'
        )
    return found[0]


def _no_kept_source(model: str, folder: Path) -> str:
    """Why a model no recipe names has no source, and what makes it again when a person made it."""
    stem = folder / model_folder.SOURCE_STEM
    missing = f'{model}: no recipe names its source, and no {stem}.pt or {stem}.onnx is kept beside its weights'
    try:
        url = common.load_manifest(folder).source.url
    except common.VerificationError:
        return missing
    for origin, how in REMAKE:
        if url.startswith(origin):
            return (
                f'{missing}: it was made on this install ({url}) before models kept their source, or the file '
                f'was removed; {how} to give it one (the tensorrt executor refuses it until it has an engine, '
                'auto serves it on rust)'
            )
    return missing


# --------------------------------------------------------------------------------------- building


def process_start(pid: int) -> str | None:
    """The start time of process ``pid`` in clock ticks since boot (field 22 of ``/proc/<pid>/stat``, proc(5)), or
    ``None`` when there is no such process or no ``/proc``."""
    try:
        stat = Path(f'/proc/{pid}/stat').read_text()
    except OSError:
        return None
    # the command name is in parentheses and may hold spaces: the fields after it start at the last ')'
    return stat[stat.rindex(')') + 2 :].split()[19]


def scratch_prefix(kind: str = SCRATCH_PREFIX) -> str:
    """``.tmp-<pid>-<start>-``: a scratch folder names its owner, so a prune can tell a live build from a dead one
    (a reused pid has another start time). No file lock: the name is the claim (repository rule)."""
    pid = os.getpid()
    return f'{kind}{pid}-{process_start(pid) or 0}-'


def scratch_in_use(folder: Path, now: float | None = None) -> bool:
    """A scratch folder that a live build owns, or that is younger than the grace period."""
    if now is None:
        now = time.time()
    try:
        if now - folder.lstat().st_mtime < SCRATCH_GRACE_S:
            return True
    except OSError:
        return True
    owner = _SCRATCH_OWNER.match(folder.name)
    return owner is not None and process_start(int(owner[1])) == owner[2]


def _profiles(needed: Needed) -> list[Profile]:
    return [Profile(shapes, 1, needed.opt_batch, needed.max_batch) for shapes in needed.profiles]


class PreparedCache:
    """The cut and proved graph of each model, made once for every precision built from it (the export, the
    cut and the identity proof cost minutes; the FP16 and the FP32 engine need the same graph)."""

    def __init__(self) -> None:
        self._items: dict[tuple[str, int], tuple[Path, Any]] = {}

    def get(self, needed: Needed, trt_dir: Path, make: Callable[[Path], Any]) -> Any:
        key = (needed.model, needed.version)
        if key not in self._items:
            root = Path(tempfile.mkdtemp(dir=trt_dir, prefix=f'{scratch_prefix()}prepared-'))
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
        want = expected_for(needed, folder, backend, ctx)
    except (common.VerificationError, OSError) as exc:
        raise BuildError(f'{needed.model}: the weights are not loadable: {exc}') from exc
    source = SOURCES[needed.family]
    checkpoint = source_checkpoint(needed.model, folder, ctx.source_dir, want.source_sha256)
    trt_dir = ctx.trt_dir(needed)
    trt_dir.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=trt_dir, prefix=scratch_prefix()))
    own = cache or PreparedCache()
    try:
        scratch = work / 'scratch'
        scratch.mkdir()
        prepared = own.get(
            needed,
            trt_dir,
            lambda root: source.prepare(folder, checkpoint, root, needed.opt_shapes),
        )
        typed, calibration = prepared.onnx_path, None
        if needed.precision == 'fp16':
            files = calibration_files(ctx.calibration_dir)
            calibration = want.calibration_sha256
            typed = scratch / 'cut.fp16.onnx'
            photos = load_bgr(files)
            data = (
                prepared.calibrate(photos, prepared.size)
                if prepared.calibrate
                else calibration_data(source, prepared, photos)
            )
            backend.bake_fp16(
                prepared.onnx_path, typed, {prepared.input_name: data}, autocast_for(needed, ctx)
            )
        engine_onnx = uint8_input.add_prefix(
            typed, scratch / 'engine.onnx', mean=prepared.mean, std=prepared.std
        )
        require_free_sides(engine_onnx, needed)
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


def require_free_sides(engine_onnx: Path, needed: Needed) -> None:
    """Refuse an engine graph that fixes the height or the width of its input where a profile's range varies it.

    A profile range only works when the graph's own axis is free (``-1`` or a name): TensorRT would refuse the build
    late, and a baked side would make every shape but one wrong. A fixed side is fine on an axis the profiles hold
    constant.

    Raises:
        BuildError: A fixed axis of the graph input that some profile varies.
    """
    graph = onnx.load(str(engine_onnx), load_external_data=False).graph
    dims = graph.input[0].type.tensor_type.shape.dim
    for axis, name in ((2, 'height'), (3, 'width')):
        fixed = dims[axis].dim_value if dims[axis].HasField('dim_value') else 0
        if fixed and any(r.min[axis - 2] != r.max[axis - 2] for r in needed.profiles):
            raise BuildError(
                f'{needed.model}: the graph fixes its input {name} at {fixed} but a profile varies it '
                f'({"; ".join(r.text() for r in needed.profiles)})'
            )


def calibration_data(source: ModuleType, prepared: Any, photos: Sequence[Any]) -> Any:
    """The calibration photos as the cut graph's own input: the family's ``v / 255`` planes, then the same
    ``(x - mean) / std`` the engine's ``uint8`` prefix applies (``prepared.mean``, ``prepared.std``)."""
    import numpy as np

    data = source.calibration_input(photos, prepared)
    if prepared.mean is None:
        return data
    shape = (1, len(prepared.mean), 1, 1)
    mean = np.asarray(prepared.mean, dtype=np.float32).reshape(shape)
    std = np.asarray(prepared.std, dtype=np.float32).reshape(shape)
    return ((data - mean) / std).astype(np.float32)


def _profile_outputs(
    needed: Needed,
    built: Built,
    prepared: Any,
    outputs: Sequence[ek.OutputTensor],
) -> list[list[ek.OutputShape]]:
    """Each profile's resolved output shapes, after checking that TensorRT resolves every output at the range's three
    shapes (``shape_min``, ``shape_opt``, ``shape_max``) to ``[max batch, rows, C]``, ``rows`` being what the family's
    ``output_rows`` says an output of that role has at that input shape (for a detector the anchors of its levels,
    ``H / stride * W / stride`` each). A size baked into the graph, a wrong level or a missing level shows here,
    whatever the sizes of the other outputs. The shapes at ``shape_max`` are recorded; the other two are checked
    only."""
    cuts = prepared.cut
    rows_of = SOURCES[needed.family].output_rows
    per_profile = []
    for wanted, resolved in zip(needed.profiles, built.resolved, strict=True):
        recorded: list[ek.OutputShape] = []
        for point, (height, width) in (
            (resolved.at_min, wanted.min),
            (resolved.at_opt, wanted.opt),
            (resolved.at_max, wanted.max),
        ):
            recorded = []
            for out, cut in zip(outputs, cuts, strict=True):
                shape = point[out.name]
                anchors = rows_of(prepared, cut, (height, width))
                if (
                    height % min(out.levels)
                    or width % min(out.levels)
                    or shape != [needed.max_batch, anchors, cut.shape[2]]
                ):
                    raise BuildError(
                        f'{needed.model}: {out.name} resolves to {shape} at {height}x{width}, '
                        f'expected [{needed.max_batch}, {anchors}, {cut.shape[2]}]'
                    )
                recorded.append(ek.OutputShape(name=out.name, shape=shape))
        per_profile.append(recorded)
    return per_profile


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
    if len(built.device_memory_bytes) != len(needed.profiles) or len(built.resolved) != len(
        needed.profiles
    ):
        raise BuildError(
            f'{needed.model}: the engine has {len(built.device_memory_bytes)} profiles'
        )
    outputs = [
        ek.OutputTensor(
            name=o.name,
            dtype=o.dtype,
            shape=o.shape,
            layout='nrc',
            role=c.role,
            levels=list(c.levels),
            sources=list(c.sources),
        )
        for o, c in zip(built.outputs, prepared.cut, strict=True)
    ]
    inputs = [
        ek.InputTensor(name=i.name, dtype=i.dtype, shape=i.shape, layout='nchw')
        for i in built.inputs
    ]
    profile_outputs = _profile_outputs(needed, built, prepared, outputs)
    fp16 = needed.precision == 'fp16'
    return ek.EngineJson(
        model=needed.model,
        version=needed.version,
        family=needed.family,
        source_sha256=want.source_sha256,
        onnx_sha256=prepared.onnx_sha256,
        model_json_sha256=want.model_json_sha256,
        safetensors_sha256=want.safetensors_sha256,
        trt=ek.Trt(version=want.trt_version, lib_version=want.trt_lib_version, cuda=want.trt_cuda),
        card=ek.Card(compute_capability=want.compute_capability, name=want.card_name),
        build=ek.Build(
            precision='fp16' if fp16 else 'fp32',
            tf32=ctx.tf32,
            autocast=autocast_for(needed, ctx) if fp16 else None,
            optimization_level=OPTIMIZATION_LEVEL,
            recipe=ek.RECIPE_VERSION,
            calibration_sha256=calibration,
            tool=tool_digest(),
        ),
        io=ek.Io(inputs=inputs, outputs=outputs),
        cut=[
            ek.CutEntry(tensor=c.tensor, buffer=c.buffer, shape=list(c.shape), dtype=c.dtype)
            for c in prepared.cut
        ],
        profiles=[
            ek.Profile(
                shape_min=list(p.shapes.min),
                shape_opt=list(p.shapes.opt),
                shape_max=list(p.shapes.max),
                min=p.min_batch,
                opt=p.opt_batch,
                max=p.max_batch,
                device_memory_bytes=memory,
                outputs=outputs,
            )
            for p, memory, outputs in zip(
                _profiles(needed), built.device_memory_bytes, profile_outputs, strict=True
            )
        ],
        plan_sha256=hashlib.sha256(built.plan).hexdigest(),
        plan_bytes=len(built.plan),
        weights_bytes=built.weights_bytes,
        built_at=datetime.now(UTC).strftime('%Y-%m-%dT%H:%M:%SZ'),
    )


def _fsync_dir(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def place(work: Path, trt_dir: Path, key: str) -> Path:
    """Move the finished scratch folder to ``trt_dir/key`` in one rename (folder mode 0755, files 0644, the
    parent directory synced after). An engine already there with the same plan (the same key, a rebuild after
    ``model.json`` changed) keeps its plan and gets the new ``engine.json`` in one atomic replace; a different plan
    is moved aside first and removed after, so a reader finds a whole engine or none."""
    for name in (ek.ENGINE_JSON, ek.ENGINE_PLAN):
        (work / name).chmod(0o644)
        with (work / name).open('rb') as handle:
            os.fsync(handle.fileno())
    work.chmod(0o755)
    target = trt_dir / key
    if target.is_dir() and not target.is_symlink():
        plan = target / ek.ENGINE_PLAN
        if (
            plan.is_file()
            and not plan.is_symlink()
            and sha256_file(plan) == sha256_file(work / ek.ENGINE_PLAN)
        ):
            atomic_write_bytes(target / ek.ENGINE_JSON, (work / ek.ENGINE_JSON).read_bytes())
            shutil.rmtree(work, ignore_errors=True)
            return target
    aside = None
    if target.exists() or target.is_symlink():
        aside = trt_dir / f'{scratch_prefix(ASIDE_PREFIX)}{key}'
        target.rename(aside)
    work.rename(target)
    _fsync_dir(trt_dir)
    if aside is not None:
        _remove(aside)
    return target


def _remove(folder: Path) -> None:
    if folder.is_symlink():
        folder.unlink()
    else:
        shutil.rmtree(folder, ignore_errors=True)


def prune(
    trt_dir: Path, wanted: Sequence[ek.Expected], *, drop_other_cards: bool = False
) -> list[Path]:
    """Remove what no ``wanted`` engine needs: scratch folders, engines of other weights or TensorRT builds,
    broken folders and older duplicates. An engine of another card is kept (``drop_other_cards`` removes it).
    A scratch folder (name starting with ``.``) is kept while the build that owns it is alive (its pid and start
    time are in the name) and for 30 minutes after it was last touched: a prune beside a running build never
    removes the builder's files."""
    if not trt_dir.is_dir():
        return []
    newest = {ek.verdict(trt_dir, w).current for w in wanted} - {None}
    removed = []
    for folder in sorted(trt_dir.iterdir()):
        if folder in newest or not (folder.is_dir() or folder.is_symlink()):
            continue
        scratch = folder.name.startswith('.')
        if scratch and scratch_in_use(folder):
            continue
        if not scratch and not drop_other_cards and _other_card_only(folder, wanted):
            continue
        _remove(folder)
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
        folder = ctx.models_dir / item.model / str(item.version)
        try:
            want = expected_for(item, folder, backend, ctx)
            groups.setdefault(trt_dir, []).append(want)
            found = ek.verdict(trt_dir, want)
            if found.current is not None and (check_only or not rebuild):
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
        except Exception as exc:  # per-engine boundary
            # One engine failing never stops the others, whatever the library raised (ModelOpt's AutoCast
            # raised a bare KeyError, which an exception list missed and which ended the whole run): the
            # line names the model, the precision and the exception type, and the run exits 1.
            reason = f'{type(exc).__name__}: {exc}'
            fatal = item.required or is_product_model(item.model)
            if not fatal:
                reason += '; the auto executor serves this model on rust'
            logger.log(
                logging.ERROR if fatal else logging.WARNING,
                '%s %s: %s',
                item.model,
                item.precision,
                reason,
            )
            lines.append({**line, 'status': 'failed', 'reason': reason})
            whole = whole and not fatal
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
        help='public photos for the FP16 bake (default: the 64 photos of the export image)',
    )
    parser.add_argument(
        '--gpu-index', type=int, help='the card to build on (default: the first visible one)'
    )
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
    select_gpu(args.gpu_index)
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
    )
    lines, whole = run(
        needed,
        ctx,
        backend or TensorRtBackend(),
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
