"""``engine.json`` (schema 2): what an engine was built from, and every reason to refuse it.

An engine is valid for one set of weights, one TensorRT build, one card model and one set of build
settings. ``engine.json`` records them beside ``engine.plan``; the folder name is the first 16 hex digits
of a digest of the fields that decide what the plan is (the key). The frame engine (plan 09 section 4.4,
``engine/crates/frame_engine/src/models/trt/engine_dir.rs``) and this module read the same file with the
same rules, held together by ``engine/crates/frame_engine/tests/golden/trt_engine_cases.json`` that
``scripts/codegen/frame_engine_trt_goldens.py`` writes from this module.

The digest is the SHA-256 of the canonical JSON (keys sorted, no white space, ASCII only, integers only,
UTF-8) of the inputs of the build: ``source_sha256``, ``onnx_sha256``, ``safetensors_sha256``, ``trt``, ``card``,
``build`` (without ``tool``) and ``profiles`` (``shape_min``, ``shape_opt``, ``shape_max`` and the batch ``min``,
``opt``, ``max`` only). What the build measured or recorded (``device_memory_bytes``, the resolved output shapes,
``built_at``, ``tool``, the plan hash) is in ``engine.json`` but outside the key.

A profile is a range of input shapes (plan 29 section 3.1): ``shape_min <= shape_opt <= shape_max`` on each of the
two axes, and a batch range ``min``, ``opt``, ``max``. A fixed shape is the range with the three shapes equal; there
is one code path and one form. An ``engine.json`` of schema 1 (one ``shape`` per profile) is ``stale``, never read.
The output shapes of a profile are recorded at ``shape_max`` and the profile's largest batch. Two cards of different models on one host have different keys and live side by side.

Refusals are checked in ``CHECK_ORDER`` and each names both values. A stale engine never runs: the status is
``missing`` (a file is absent), ``corrupt`` (a symbolic link where a regular file or folder belongs, unreadable
or malformed, the plan differs from its recorded hash, or the folder name is not the digest of the fields: a
tampered key) or ``stale`` (readable and whole, but built from something else than what is asked for now).

The reader is as strict as serde with ``deny_unknown_fields``: a duplicate key, a NaN or an infinity, a missing or
unknown field, a value of another JSON type (``"yes"`` or ``1`` for a boolean, ``true`` for a number) refuse the
file. The ``found`` text of every refusal is built by this module, never taken from a library, so the Rust reader
produces the same text; it is normative for the cases of the golden file. A document with several defects
reports any one of them; the golden holds single-defect documents. Texts of a malformed ``engine.json``:
``not JSON``, ``duplicate key <k>``, ``non-finite number at <path>``, ``missing field <path>``,
``unknown field <path>``, ``wrong type at <path>``, ``invalid value at <path>``; a path is the dotted field names
with ``[i]`` for an array index, ``$`` for the document.

Which engine wins: of the current engines of a folder the one with the highest ``built_at``, then the greatest
folder name; folders starting with ``.`` are scratch and skipped.

Docs read: Pydantic 2.14 strict models and ``Annotated`` constraints; Python 3.13 ``json.dumps``
(``sort_keys``, ``separators``, ``ensure_ascii``) and ``hashlib.sha256``; the canonical form is
the plan's own, nothing here replaces a standard.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)

from src.utils.http_download import sha256_file


if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path

SCHEMA_VERSION = 2
#: The fields of a profile that are inputs of the build (the key); the rest of a profile is measured.
PROFILE_KEYED = ('shape_min', 'shape_opt', 'shape_max', 'min', 'opt', 'max')
ENGINE_JSON = 'engine.json'
ENGINE_PLAN = 'engine.plan'
KEY_LENGTH = 16
#: Changes whenever the build recipe (``build_engines.py``, ``sources/``, the cut, the bake) changes what a plan
#: is; an engine of another recipe is stale. The Rust engine holds the same number.
RECIPE_VERSION = 3
_PRINTABLE_ASCII = r'^[\x20-\x7e]+$'

#: The order the checks run in, and what the field of a refusal is called. A folder that fails several
#: checks reports the earliest; a repository with several folders reports the one that got furthest.
CHECK_ORDER = (
    'symlink',
    'engine.json',
    'engine.plan',
    'schema_version',
    'plan_sha256',
    'key',
    'model',
    'version',
    'model_json_sha256',
    'safetensors_sha256',
    'source_sha256',
    'onnx_sha256',
    'trt.version',
    'trt.lib_version',
    'trt.cuda',
    'card.compute_capability',
    'card.name',
    'build.precision',
    'build.tf32',
    'build.recipe',
    'build.autocast',
    'build.calibration_sha256',
    'profiles',
)

Sha = Annotated[str, StringConstraints(pattern=r'^[0-9a-f]{64}$')]
Text = Annotated[str, StringConstraints(min_length=1, pattern=_PRINTABLE_ASCII)]
Whole = Annotated[int, Field(strict=True)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)


class Trt(_Strict):
    """The TensorRT build: ``version`` is ``tensorrt.__version__``, ``lib_version`` is ``getInferLibVersion()``
    (``major * 10000 + minor * 100 + patch``) and ``cuda`` the CUDA flavour of the wheel (``cu13``)."""

    version: Annotated[str, StringConstraints(pattern=r'^\d+\.\d+\.\d+\.\d+$')]
    lib_version: Annotated[Whole, Field(ge=10000)]
    cuda: Annotated[str, StringConstraints(pattern=r'^cu\d+$')]


class Card(_Strict):
    compute_capability: Annotated[str, StringConstraints(pattern=r'^\d+\.\d+$')]
    name: Text


class Autocast(_Strict):
    """ModelOpt AutoCast settings (guide "AutoCast (ONNX)", 0.48.0); ``reason`` says why a value is not the default."""

    data_max: Annotated[Whole, Field(gt=0)]
    init_max: Annotated[Whole, Field(gt=0)]
    nodes_to_exclude: list[Text]
    reason: Text


class Build(_Strict):
    precision: Literal['fp16', 'fp32']
    tf32: bool
    autocast: Autocast | None
    optimization_level: Annotated[Whole, Field(ge=0, le=5)]
    recipe: Annotated[Whole, Field(ge=1)]
    calibration_sha256: Sha | None
    tool: Sha  # provenance: a digest of the recipe's text; never checked, never keyed

    @model_validator(mode='after')
    def _fp16_needs_its_bake(self) -> Build:
        baked = self.autocast is not None and self.calibration_sha256 is not None
        if (self.precision == 'fp16') != baked:
            raise ValueError(
                'an fp16 engine records its AutoCast settings and calibration; fp32 has none'
            )
        return self


class IoTensor(_Strict):
    """A tensor of the engine as TensorRT reports it: name, dtype, shape (``-1`` where dynamic)."""

    name: Text
    dtype: Text
    shape: list[Whole]


class InputTensor(IoTensor):
    """The image input; ``layout`` is the order of the axes of ``shape``."""

    layout: Literal['nchw']


class OutputTensor(IoTensor):
    """One engine output and the identity of the buffer it fills, which a reader binds by and refuses a mismatch of
    (two outputs may have the same size): ``role`` (``box``: the head's raw box maps, ``cls``: the class
    probabilities, ``kpt``: the raw key-point maps, ``angle``: the raw angle maps, ``logits``: a classifier's one
    row of padded logits, ``coef``: the raw mask-coefficient maps, ``proto``: the prototypes of a segmentation
    head), ``levels`` (the stride of each level, in the order the levels' rows follow each other; ``[1]`` for
    ``logits``) and ``sources`` (the ONNX tensor of each level it was made from, in the same order). ``layout``
    is ``nrc``:
    ``[batch][rows][C]``, ``rows`` the ``H * W`` rows of the first level in ``y * W + x`` order, then the next
    level's, as the lowered program lays out its flat anchor buffers."""

    layout: Literal['nrc']
    role: Text
    levels: Annotated[list[Annotated[Whole, Field(ge=1)]], Field(min_length=1)]
    sources: Annotated[list[Text], Field(min_length=1)]


class Io(_Strict):
    inputs: list[InputTensor] = Field(min_length=1)
    outputs: list[OutputTensor] = Field(min_length=1)


class CutEntry(_Strict):
    """One tensor the trunk hands to the tail: the ONNX tensor, the tail buffer it fills, its shape, its dtype."""

    tensor: Text
    buffer: Text
    shape: list[Whole]
    dtype: Text


class OutputShape(_Strict):
    """An output's shape at one profile's largest batch and shape, as an execution context resolves it."""

    name: Text
    shape: Annotated[list[Annotated[Whole, Field(ge=1)]], Field(min_length=1)]


Pair = Annotated[list[Whole], Field(min_length=2, max_length=2)]


@dataclass(frozen=True)
class ShapeRange:
    """The input shapes ``(height, width)`` a profile serves: ``min`` and ``max`` bound each axis, ``opt`` is the shape
    the kernels are tuned for. A fixed shape is the range with the three equal."""

    min: tuple[int, int]
    opt: tuple[int, int]
    max: tuple[int, int]

    @classmethod
    def fixed(cls, shape: tuple[int, int]) -> ShapeRange:
        return cls(shape, shape, shape)

    def text(self) -> str:
        """``HxW..HxW (opt HxW)``: how a refusal prints the range."""
        return f'{_hw(self.min)}..{_hw(self.max)} (opt {_hw(self.opt)})'


def _hw(shape: Sequence[int]) -> str:
    return f'{shape[0]}x{shape[1]}'


class Profile(_Strict):
    shape_min: Pair
    shape_opt: Pair
    shape_max: Pair
    min: Annotated[Whole, Field(ge=1)]
    opt: Whole
    max: Whole
    device_memory_bytes: Annotated[Whole, Field(ge=0)]
    outputs: list[OutputShape]

    @model_validator(mode='after')
    def _ordered(self) -> Profile:
        if not self.min <= self.opt <= self.max:
            raise ValueError('a profile needs min <= opt <= max')
        if min(self.shape_min) < 1:
            raise ValueError('a profile shape is positive')
        if not all(
            lo <= mid <= hi
            for lo, mid, hi in zip(self.shape_min, self.shape_opt, self.shape_max, strict=True)
        ):
            raise ValueError('a profile needs shape_min <= shape_opt <= shape_max on each axis')
        return self

    def shapes(self) -> ShapeRange:
        return ShapeRange(
            (self.shape_min[0], self.shape_min[1]),
            (self.shape_opt[0], self.shape_opt[1]),
            (self.shape_max[0], self.shape_max[1]),
        )


class EngineJson(_Strict):
    schema_version: Literal[2] = 2
    model: Text
    version: Annotated[Whole, Field(ge=1)]
    family: Text
    source_sha256: Sha
    onnx_sha256: Sha
    model_json_sha256: Sha
    safetensors_sha256: Sha
    trt: Trt
    card: Card
    build: Build
    io: Io
    cut: list[CutEntry]
    profiles: list[Profile] = Field(min_length=1)
    plan_sha256: Sha
    plan_bytes: Annotated[Whole, Field(gt=0)]
    weights_bytes: Annotated[Whole, Field(ge=0)]
    built_at: Annotated[str, StringConstraints(pattern=r'^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$')]


@dataclass(frozen=True)
class Expected:
    """What the engine is asked to serve now: the loaded model, the library, the card, the settings.

    ``onnx_sha256``, ``autocast`` and ``calibration_sha256`` are checked only when given: the frame engine does
    not know them, the installer knows the last two before it builds and the first only after it exported.
    """

    model: str
    version: int
    source_sha256: str
    model_json_sha256: str
    safetensors_sha256: str
    trt_version: str
    trt_lib_version: int
    trt_cuda: str
    compute_capability: str
    card_name: str
    precision: str
    profiles: tuple[ShapeRange, ...]
    max_batch: int
    tf32: bool = True
    recipe: int = RECIPE_VERSION
    onnx_sha256: str | None = None
    autocast: Autocast | None = None
    calibration_sha256: str | None = None


class EngineRefusalError(Exception):
    """An engine that must not run: which check failed, what was wanted and what the folder holds."""

    def __init__(self, status: str, field: str, expected: str, found: str) -> None:
        self.status, self.field, self.expected, self.found = status, field, expected, found
        super().__init__(f'{status}: {field}: expected {expected}, found {found}')


def canonical_json(value: Any) -> str:
    """Keys sorted, no white space, ASCII only: the text the digest is taken over (strings are printable ASCII
    and numbers are integers by the models above, so every JSON writer agrees on it)."""
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True)


def keyed(engine: EngineJson) -> dict[str, Any]:
    """The inputs of the build, the fields the key is the digest of."""
    body = engine.model_dump(mode='json')
    body['build'] = {k: v for k, v in body['build'].items() if k != 'tool'}
    body['profiles'] = [{k: p[k] for k in PROFILE_KEYED} for p in body['profiles']]
    return {
        name: body[name]
        for name in (
            'source_sha256',
            'onnx_sha256',
            'safetensors_sha256',
            'trt',
            'card',
            'build',
            'profiles',
        )
    }


def key_digest(engine: EngineJson) -> str:
    """The SHA-256 (hex) of the canonical JSON of the inputs of the build."""
    return hashlib.sha256(canonical_json(keyed(engine)).encode('utf-8')).hexdigest()


def key_name(engine: EngineJson) -> str:
    """The folder name of an engine: the first 16 hex digits of its digest."""
    return key_digest(engine)[:KEY_LENGTH]


def render(engine: EngineJson) -> str:
    """The text of ``engine.json``: indented, keys in field order, one trailing newline."""
    return json.dumps(engine.model_dump(mode='json'), indent=2) + '\n'


class _RefusedError(Exception):
    """A document the reader refuses, with the text of the refusal."""


class _NonFinite:
    """What the JSON parser puts where it met ``NaN``, ``Infinity`` or a number too large for a double."""


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise _RefusedError(f'duplicate key {key}')
        out[key] = value
    return out


def _finite_float(text: str) -> float | _NonFinite:
    value = float(text)
    return value if math.isfinite(value) else _NonFinite()


def _path(parts: Sequence[Any]) -> str:
    out = ''
    for part in parts:
        out += f'[{part}]' if isinstance(part, int) else f'{"." if out else ""}{part}'
    return out or '$'


def _first_non_finite(value: Any, parts: tuple[Any, ...] = ()) -> str | None:
    if isinstance(value, _NonFinite):
        return _path(parts)
    children: Iterable[tuple[Any, Any]] = ()
    if isinstance(value, dict):
        children = value.items()
    elif isinstance(value, list):
        children = enumerate(value)
    for key, child in children:
        found = _first_non_finite(child, (*parts, key))
        if found is not None:
            return found
    return None


class JsonRefusedError(Exception):
    """A JSON text the strict reader refuses; the message is the refusal text."""


def loads_strict(text: str) -> Any:
    """``json.loads`` that refuses a duplicate key, ``NaN``, an infinity and a number too large for a double.

    Raises:
        JsonRefusedError: ``not JSON``, ``duplicate key <k>`` or ``non-finite number at <path>``.
    """
    try:
        document = json.loads(
            text,
            object_pairs_hook=_no_duplicates,
            parse_constant=lambda _name: _NonFinite(),
            parse_float=_finite_float,
        )
    except _RefusedError as exc:
        raise JsonRefusedError(str(exc)) from None
    except (ValueError, RecursionError):
        raise JsonRefusedError('not JSON') from None
    bad = _first_non_finite(document)
    if bad is not None:
        raise JsonRefusedError(f'non-finite number at {bad}')
    return document


def _kind_of_error(error_type: str) -> str:
    if error_type == 'missing':
        return 'missing field'
    if error_type == 'extra_forbidden':
        return 'unknown field'
    if error_type.endswith(('_type', '_parsing')):
        return 'wrong type at'
    return 'invalid value at'


def parse_engine_json(text: str) -> EngineJson:
    """The ``engine.json`` in ``text``.

    Raises:
        EngineRefusalError: ``corrupt`` with a text of the list in the module docstring, or ``stale`` for
            another ``schema_version``.
    """

    def corrupt(found: str) -> EngineRefusalError:
        return EngineRefusalError('corrupt', ENGINE_JSON, 'schema 2', found)

    try:
        document = loads_strict(text)
    except JsonRefusedError as exc:
        raise corrupt(str(exc)) from None
    if not isinstance(document, dict):
        raise corrupt('wrong type at $')
    version = document.get('schema_version')
    if 'schema_version' not in document:
        raise corrupt('missing field schema_version')
    if type(version) is not int:
        raise corrupt('wrong type at schema_version')
    if version != SCHEMA_VERSION:
        raise EngineRefusalError('stale', 'schema_version', str(SCHEMA_VERSION), str(version))
    try:
        return EngineJson.model_validate(document)
    except ValidationError as exc:
        first = exc.errors()[0]
        raise corrupt(f'{_kind_of_error(first["type"])} {_path(first["loc"])}') from None


def _plain(path: Path) -> bool:
    return not path.is_symlink()


def read_engine_json(folder: Path) -> EngineJson:
    """The folder's ``engine.json``; ``EngineRefusalError`` when it is absent, unreadable or of another schema."""
    path = folder / ENGINE_JSON
    try:
        text = path.read_text(encoding='utf-8')
    except FileNotFoundError:
        raise EngineRefusalError('missing', ENGINE_JSON, 'a file', 'absent') from None
    except UnicodeDecodeError:
        raise EngineRefusalError('corrupt', ENGINE_JSON, 'schema 2', 'not JSON') from None
    except OSError as exc:
        raise EngineRefusalError(
            'corrupt', ENGINE_JSON, 'a readable file', exc.strerror or 'unreadable'
        ) from exc
    return parse_engine_json(text)


def covers(engine: EngineJson, wanted: ShapeRange, max_batch: int) -> bool:
    """A profile of the engine has the same three shapes as ``wanted``, a smallest batch of 1 and ``max_batch`` as its
    largest."""
    return any(p.shapes() == wanted and p.min <= 1 and p.max == max_batch for p in engine.profiles)


def _profiles_text(engine: EngineJson) -> str:
    return '; '.join(f'{p.shapes().text()} batch {p.min}..={p.max}' for p in engine.profiles)


def _autocast_text(autocast: Autocast | None) -> str:
    return 'none' if autocast is None else canonical_json(autocast.model_dump(mode='json'))


def check_engine(folder: Path, expected: Expected) -> EngineJson:
    """The engine of ``folder`` when it may serve ``expected``; otherwise the first ``EngineRefusalError``.

    A symbolic link where the folder or one of its two files belongs is refused: an engine is the regular
    files the build wrote, never something that points elsewhere.
    """
    for link in (folder, folder / ENGINE_JSON, folder / ENGINE_PLAN):
        if not _plain(link):
            raise EngineRefusalError(
                'corrupt', 'symlink', 'a regular file or folder', f'{link.name} is a symbolic link'
            )
    for name in (ENGINE_JSON, ENGINE_PLAN):
        if not (folder / name).is_file():
            raise EngineRefusalError('missing', name, 'a file', 'absent')
    engine = read_engine_json(folder)
    plan_sha = sha256_file(folder / ENGINE_PLAN)
    if plan_sha != engine.plan_sha256 or (folder / ENGINE_PLAN).stat().st_size != engine.plan_bytes:
        raise EngineRefusalError('corrupt', 'plan_sha256', engine.plan_sha256, plan_sha)
    if folder.name != key_name(engine):
        raise EngineRefusalError('corrupt', 'key', key_name(engine), folder.name)
    checks: list[tuple[str, str, str]] = [
        ('model', expected.model, engine.model),
        ('version', str(expected.version), str(engine.version)),
        ('model_json_sha256', expected.model_json_sha256, engine.model_json_sha256),
        ('safetensors_sha256', expected.safetensors_sha256, engine.safetensors_sha256),
        ('source_sha256', expected.source_sha256, engine.source_sha256),
    ]
    if expected.onnx_sha256 is not None:
        checks.append(('onnx_sha256', expected.onnx_sha256, engine.onnx_sha256))
    checks += [
        ('trt.version', expected.trt_version, engine.trt.version),
        ('trt.lib_version', str(expected.trt_lib_version), str(engine.trt.lib_version)),
        ('trt.cuda', expected.trt_cuda, engine.trt.cuda),
        ('card.compute_capability', expected.compute_capability, engine.card.compute_capability),
        ('card.name', expected.card_name, engine.card.name),
        ('build.precision', expected.precision, engine.build.precision),
        ('build.tf32', str(expected.tf32).lower(), str(engine.build.tf32).lower()),
        ('build.recipe', str(expected.recipe), str(engine.build.recipe)),
    ]
    if expected.autocast is not None:
        checks.append(
            (
                'build.autocast',
                _autocast_text(expected.autocast),
                _autocast_text(engine.build.autocast),
            )
        )
    if expected.calibration_sha256 is not None:
        checks.append(
            (
                'build.calibration_sha256',
                expected.calibration_sha256,
                str(engine.build.calibration_sha256),
            )
        )
    for field, wanted, found in checks:
        if wanted != found:
            raise EngineRefusalError('stale', field, wanted, found)
    for wanted_range in expected.profiles:
        if not covers(engine, wanted_range, expected.max_batch):
            wanted = f'{wanted_range.text()} batch 1..={expected.max_batch}'
            raise EngineRefusalError('stale', 'profiles', wanted, _profiles_text(engine))
    return engine


@dataclass(frozen=True)
class Verdict:
    """What a model's ``trt/`` folder holds for ``expected``: the current engine, or why none is."""

    current: Path | None
    refusal: EngineRefusalError | None


def verdict(trt_dir: Path, expected: Expected) -> Verdict:
    """The engine to run under ``trt_dir``: of the current ones the highest ``built_at``, then the greatest folder
    name. With none current, the refusal of the folder that got furthest in ``CHECK_ORDER`` (the greatest folder
    name on a tie); ``missing`` when there is no folder. Folders starting with ``.`` are scratch."""
    folders = sorted(
        (p for p in (trt_dir.iterdir() if trt_dir.is_dir() else []) if _is_key_folder(p)),
        key=lambda p: p.name,
    )
    best: tuple[int, str, EngineRefusalError] | None = None
    winner: tuple[str, str, Path] | None = None
    for folder in folders:
        try:
            engine = check_engine(folder, expected)
        except EngineRefusalError as refusal:
            ranked = (_rank(refusal), folder.name, refusal)
            if best is None or ranked[:2] > best[:2]:
                best = ranked
        else:
            ranked_win = (engine.built_at, folder.name, folder)
            if winner is None or ranked_win[:2] > winner[:2]:
                winner = ranked_win
    if winner is not None:
        return Verdict(winner[2], None)
    if best is not None:
        return Verdict(None, best[2])
    return Verdict(None, EngineRefusalError('missing', ENGINE_JSON, 'a folder', 'none'))


def _is_key_folder(path: Path) -> bool:
    return (path.is_dir() or path.is_symlink()) and not path.name.startswith('.')


def _rank(refusal: EngineRefusalError) -> int:
    return CHECK_ORDER.index(refusal.field) if refusal.field in CHECK_ORDER else -1
