"""The ``model.json`` manifest and the structural verifier shared by every weight converter.

A converted model is a folder with ``model.safetensors`` (FP32; FP16 is made at load) and ``model.json``.
The manifest records the architecture, the input shape, the class names (identity is the name, never an
index), the family's own ``spec`` (the graph's live attributes: a converter fills it, the engine builds the
network from it), every tensor's shape, precision and SHA-256, the file's SHA-256, the SHA-256 of the upstream
checkpoint, the converter versions and the verification result. The engine loads a model only when
``verification.passed`` is true and the hashes match; ``verify_model`` is the one place that sets it.

Docs read: safetensors 0.8.0 (``safetensors.numpy.save_file``, ``safe_open``; format spec at
https://huggingface.co/docs/safetensors/index), Python ``hashlib``. Plan section 6.4 and 6.6.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from safetensors import safe_open
from safetensors.numpy import save_file


if TYPE_CHECKING:
    from pathlib import Path


MODEL_FILE = 'model.safetensors'
MANIFEST_FILE = 'model.json'
_SHA256 = re.compile(r'^[0-9a-f]{64}$')
_DTYPES = {'fp32': 'F32', 'fp16': 'F16'}
_NUMPY = {'fp32': np.float32, 'fp16': np.float16}


class ConversionError(Exception):
    """A converter input is unusable (a bad tensor, an unknown precision)."""


class VerificationError(Exception):
    """The folder is not a model the engine may load; ``problems`` lists every reason."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = list(problems)
        super().__init__('; '.join(self.problems))


class _Strict(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)


def _digest(value: str) -> str:
    if not _SHA256.match(value):
        raise ValueError('not a lower-case SHA-256 hex digest')
    return value


class TensorEntry(_Strict):
    shape: list[int]
    precision: Literal['fp32', 'fp16']
    sha256: str

    _check_sha = field_validator('sha256')(_digest)


class FileEntry(_Strict):
    name: Literal['model.safetensors']
    sha256: str
    bytes: int = Field(ge=1)

    _check_sha = field_validator('sha256')(_digest)


class SourceEntry(_Strict):
    """The upstream checkpoint: never a mirror, pinned by SHA-256."""

    name: str = Field(min_length=1)
    url: str = Field(min_length=1)
    sha256: str

    _check_sha = field_validator('sha256')(_digest)


class ConverterEntry(_Strict):
    name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    tools: dict[str, str] = Field(default_factory=dict)


class Verification(_Strict):
    """What was checked. ``passed`` is true only when structure and every numeric check passed."""

    passed: bool
    structure: bool
    rtol: float = Field(gt=0)
    modules: dict[str, float] = Field(default_factory=dict)
    outputs: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode='after')
    def _passed_needs_evidence(self) -> Verification:
        if self.passed and not (self.structure and self.modules and len(self.outputs) >= 2):
            raise ValueError('passed needs structure, module errors and outputs on two images')
        if self.passed and any(
            e > self.rtol for e in (*self.modules.values(), *self.outputs.values())
        ):
            raise ValueError('passed with an error above rtol')
        return self


class ModelManifest(_Strict):
    schema_version: Literal[1] = 1
    name: str = Field(min_length=1)
    version: int = Field(ge=1)
    architecture: str = Field(min_length=1)
    scale: str = Field(min_length=1)
    task: Literal['detect', 'segment', 'pose', 'classify', 'obb'] | None = None
    input_shape: list[int] = Field(min_length=1)
    class_names: list[str]
    num_classes: int = Field(ge=0)
    spec: dict[str, Any] = Field(default_factory=dict)
    # The lowest score a compact read of a detector's output may drop. A reader that finds no
    # floor reads every anchor: the field is an offer, never a requirement.
    decode_score_floor: float | None = Field(default=None, gt=0, le=1)
    file: FileEntry
    tensors: dict[str, TensorEntry] = Field(min_length=1)
    source: SourceEntry
    converter: ConverterEntry
    verification: Verification

    @model_validator(mode='after')
    def _classes(self) -> ModelManifest:
        if len(self.class_names) != self.num_classes:
            raise ValueError(
                f'num_classes {self.num_classes} but {len(self.class_names)} class names'
            )
        if len(set(self.class_names)) != len(self.class_names) or '' in self.class_names:
            raise ValueError('class names must be unique and not empty')
        return self


@dataclass(frozen=True)
class ModelSpec:
    """What the converter expects the weights to be: the structure a verifier holds the file to."""

    name: str
    version: int
    architecture: str
    scale: str
    input_shape: tuple[int, ...]
    class_names: tuple[str, ...]
    num_classes: int  # read from the head tensor, not from the names
    tensor_shapes: Mapping[str, tuple[int, ...]]
    precision: Literal['fp32', 'fp16'] = 'fp32'
    spec: Mapping[str, Any] = field(default_factory=dict)  # the family's graph attributes
    task: str | None = (
        None  # what the model does (detect, segment, pose, classify, obb), where that applies
    )
    decode_score_floor: float | None = None  # a detector's compact-read floor, where it has one


def _canonical(value: Mapping[str, Any]) -> str:
    """Key-sorted JSON text, so tuples and lists compare as the file stores them."""
    return json.dumps(value, sort_keys=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def tensor_sha256(array: np.ndarray) -> str:
    """SHA-256 over the tensor's C-order little-endian bytes (the bytes the file stores)."""
    return hashlib.sha256(
        np.ascontiguousarray(array).astype(array.dtype.newbyteorder('<')).tobytes()
    ).hexdigest()


def fold_batch_norm(
    weight: np.ndarray,
    bias: np.ndarray | None,
    gamma: np.ndarray,
    beta: np.ndarray,
    mean: np.ndarray,
    var: np.ndarray,
    eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Fold an inference batch norm into the preceding conv or linear layer (output channel on axis 0).

    ``w' = w * gamma / sqrt(var + eps)`` and ``b' = (b - mean) * gamma / sqrt(var + eps) + beta``.
    """
    scale = (gamma.astype(np.float64) / np.sqrt(var.astype(np.float64) + eps)).astype(np.float32)
    folded_w = weight * scale.reshape((-1,) + (1,) * (weight.ndim - 1))
    base = np.zeros_like(mean) if bias is None else bias
    folded_b = (base - mean) * scale + beta
    return folded_w.astype(np.float32), folded_b.astype(np.float32)


def write_model(
    out_dir: Path,
    tensors: Mapping[str, np.ndarray],
    spec: ModelSpec,
    source: SourceEntry,
    converter: ConverterEntry,
) -> ModelManifest:
    """Write ``model.safetensors`` and an unverified ``model.json`` (``verification.passed`` false).

    The caller runs the numeric checks next and calls ``verify_model`` to set the verdict.
    """
    want = _NUMPY[spec.precision]
    bad = sorted(n for n, a in tensors.items() if a.dtype != want)
    if bad:
        raise ConversionError(f'tensors not {spec.precision}: {bad}')
    if not tensors:
        raise ConversionError('no tensors to write')
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / MODEL_FILE
    save_file({n: np.ascontiguousarray(a) for n, a in tensors.items()}, str(path))
    manifest = ModelManifest(
        name=spec.name,
        version=spec.version,
        architecture=spec.architecture,
        scale=spec.scale,
        task=spec.task,
        input_shape=list(spec.input_shape),
        class_names=list(spec.class_names),
        num_classes=spec.num_classes,
        spec=dict(spec.spec),
        decode_score_floor=spec.decode_score_floor,
        file=FileEntry(name=MODEL_FILE, sha256=sha256_file(path), bytes=path.stat().st_size),
        tensors={
            n: TensorEntry(shape=list(a.shape), precision=spec.precision, sha256=tensor_sha256(a))
            for n, a in sorted(tensors.items())
        },
        source=source,
        converter=converter,
        verification=Verification(passed=False, structure=False, rtol=1e-4),
    )
    store_manifest(out_dir, manifest)
    return manifest


def store_manifest(folder: Path, manifest: ModelManifest) -> None:
    text = json.dumps(manifest.model_dump(mode='json'), indent=2, sort_keys=True) + '\n'
    (folder / MANIFEST_FILE).write_text(text, encoding='utf-8')


def read_manifest(path: Path) -> ModelManifest:
    """Read and validate one manifest file; a missing or malformed file is a ``VerificationError``."""
    try:
        return ModelManifest.model_validate_json(path.read_text(encoding='utf-8'))
    except (OSError, ValidationError) as exc:
        raise VerificationError([f'{path}: {exc}']) from exc


def load_manifest(folder: Path) -> ModelManifest:
    """``model.json`` of a model folder."""
    return read_manifest(folder / MANIFEST_FILE)


def structure_problems(folder: Path, spec: ModelSpec) -> list[str]:
    """Every way the folder differs from ``spec``: missing or extra tensors, shapes, precision, hashes,
    the class count against the names, the identity fields. Empty means the structure is sound."""
    try:
        manifest = load_manifest(folder)
    except VerificationError as exc:
        return exc.problems
    problems: list[str] = []
    for name, want, got in (
        ('name', spec.name, manifest.name),
        ('version', spec.version, manifest.version),
        ('architecture', spec.architecture, manifest.architecture),
        ('scale', spec.scale, manifest.scale),
        ('task', spec.task, manifest.task),
        ('input_shape', list(spec.input_shape), manifest.input_shape),
        ('class_names', list(spec.class_names), manifest.class_names),
        ('num_classes', spec.num_classes, manifest.num_classes),
        ('decode_score_floor', spec.decode_score_floor, manifest.decode_score_floor),
    ):
        if want != got:
            problems.append(f'{name}: manifest {got!r}, expected {want!r}')
    if _canonical(spec.spec) != _canonical(manifest.spec):
        problems.append('spec: the manifest differs from the architecture the source defines')
    if len(spec.class_names) != spec.num_classes:
        problems.append(
            f'class count {spec.num_classes} from the head, {len(spec.class_names)} names'
        )
    path = folder / MODEL_FILE
    if not path.is_file():
        return [*problems, f'{MODEL_FILE} is missing']
    if sha256_file(path) != manifest.file.sha256:
        problems.append(f'{MODEL_FILE}: SHA-256 differs from the manifest')
    problems += _tensor_problems(path, manifest, spec)
    return problems


def _tensor_problems(path: Path, manifest: ModelManifest, spec: ModelSpec) -> list[str]:
    problems: list[str] = []
    expected = dict(spec.tensor_shapes)
    with safe_open(str(path), framework='np') as f:
        names = set(f.keys())
        problems += [f'tensor {n}: missing from the file' for n in sorted(set(expected) - names)]
        problems += [f'tensor {n}: not expected' for n in sorted(names - set(expected))]
        for n in sorted(names & set(expected)):
            array = f.get_tensor(n)
            if tuple(array.shape) != tuple(expected[n]):
                problems.append(
                    f'tensor {n}: shape {tuple(array.shape)}, expected {tuple(expected[n])}'
                )
            if array.dtype != _NUMPY[spec.precision]:
                problems.append(f'tensor {n}: dtype {array.dtype}, expected {spec.precision}')
            entry = manifest.tensors.get(n)
            if entry is None:
                problems.append(f'tensor {n}: not in the manifest')
            elif entry.sha256 != tensor_sha256(array) or entry.shape != list(array.shape):
                problems.append(f'tensor {n}: differs from the manifest')
    problems += [
        f'tensor {n}: in the manifest, not in the file'
        for n in sorted(set(manifest.tensors) - names)
    ]
    return problems


def verify_model(
    folder: Path,
    spec: ModelSpec,
    *,
    module_errors: Mapping[str, float],
    output_errors: Mapping[str, float],
    rtol: float = 1e-4,
) -> ModelManifest:
    """Check the structure, then record the numeric results and the verdict in ``model.json``.

    Raises ``VerificationError`` (and leaves ``passed`` false on disk) when anything fails: fail closed.
    """
    manifest = load_manifest(folder)
    problems = structure_problems(folder, spec)
    problems += [
        f'module {n}: {e:.3g} above rtol {rtol}'
        for n, e in sorted(module_errors.items())
        if e > rtol
    ]
    problems += [
        f'output {n}: {e:.3g} above rtol {rtol}'
        for n, e in sorted(output_errors.items())
        if e > rtol
    ]
    if not module_errors:
        problems.append('no module was compared')
    if len(output_errors) < 2:
        problems.append('final outputs need two images')
    if problems:
        store_manifest(
            folder,
            manifest.model_copy(
                update={'verification': Verification(passed=False, structure=False, rtol=rtol)}
            ),
        )
        raise VerificationError(problems)
    verification = Verification(
        passed=True,
        structure=True,
        rtol=rtol,
        modules=dict(module_errors),
        outputs=dict(output_errors),
    )
    done = manifest.model_copy(update={'verification': verification})
    store_manifest(folder, done)
    return done


def require_loadable(folder: Path) -> ModelManifest:
    """The engine's rule: the manifest passed verification and the file's hash still matches."""
    manifest = load_manifest(folder)
    path = folder / MODEL_FILE
    if not manifest.verification.passed:
        raise VerificationError([f'{folder}: verification did not pass'])
    if not path.is_file() or sha256_file(path) != manifest.file.sha256:
        raise VerificationError([f'{path}: SHA-256 differs from the manifest'])
    return manifest
