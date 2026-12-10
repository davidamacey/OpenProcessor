"""``engine.json`` (schema 1): what an engine was built from, and every reason to refuse it.

An engine is valid for one set of weights, one TensorRT build, one card model and one set of build
settings. ``engine.json`` records them beside ``engine.plan``; the folder name is the first 16 hex digits
of a digest of the fields that decide what the plan is (the key). The frame engine (plan 09 section 4.4,
``engine/crates/frame_engine/src/models/trt/engine_dir.rs``) and this module read the same file with the
same rules, held together by ``engine/crates/frame_engine/tests/golden/trt_engine_cases.json`` that
``scripts/codegen/frame_engine_trt_goldens.py`` writes from this module.

The digest is the SHA-256 of the canonical JSON (keys sorted, no white space, ASCII only, integers only,
UTF-8) of ``source_sha256``, ``onnx_sha256``, ``safetensors_sha256``, ``trt``, ``card``, ``build`` and
``profiles``. Two cards of different models on one host have different keys and live side by side.

Refusals are checked in ``CHECK_ORDER`` and each names both values. A stale engine never runs: the status is
``missing`` (a file is absent), ``corrupt`` (unreadable, the plan differs from its recorded hash, or the
folder name is not the digest of the fields: a tampered key) or ``stale`` (readable and whole, but built from
something else than what is asked for now).

Docs read: Pydantic 2.14 strict models and ``Annotated`` constraints; Python 3.13 ``json.dumps``
(``sort_keys``, ``separators``, ``ensure_ascii``) and ``hashlib.sha256``; the canonical form is
the plan's own, nothing here replaces a standard.
"""

from __future__ import annotations

import hashlib
import json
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


if TYPE_CHECKING:
    from pathlib import Path

SCHEMA_VERSION = 1
ENGINE_JSON = 'engine.json'
ENGINE_PLAN = 'engine.plan'
KEY_LENGTH = 16
_PRINTABLE_ASCII = r'^[\x20-\x7e]+$'

#: The order the checks run in, and what the field of a refusal is called. A folder that fails several
#: checks reports the earliest; a repository with several folders reports the one that got furthest.
CHECK_ORDER = (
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
    'trt.version',
    'card.compute_capability',
    'card.name',
    'build.precision',
    'build.tf32',
    'profiles',
)

Sha = Annotated[str, StringConstraints(pattern=r'^[0-9a-f]{64}$')]
Text = Annotated[str, StringConstraints(min_length=1, pattern=_PRINTABLE_ASCII)]
Whole = Annotated[int, Field(strict=True)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)


class Trt(_Strict):
    version: Annotated[str, StringConstraints(pattern=r'^\d+\.\d+\.\d+\.\d+$')]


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
    calibration_sha256: Sha | None
    tool: Sha

    @model_validator(mode='after')
    def _fp16_needs_its_bake(self) -> Build:
        baked = self.autocast is not None and self.calibration_sha256 is not None
        if (self.precision == 'fp16') != baked:
            raise ValueError(
                'an fp16 engine records its AutoCast settings and calibration; fp32 has none'
            )
        return self


class IoTensor(_Strict):
    name: Text
    dtype: Text
    shape: list[Whole]


class Io(_Strict):
    inputs: list[IoTensor] = Field(min_length=1)
    outputs: list[IoTensor] = Field(min_length=1)


class CutEntry(_Strict):
    """One tensor the trunk hands to the tail: the ONNX tensor, the tail buffer it fills, its shape, its dtype."""

    tensor: Text
    buffer: Text
    shape: list[Whole]
    dtype: Text


class Profile(_Strict):
    shape: Annotated[list[Whole], Field(min_length=2, max_length=2)]
    min: Annotated[Whole, Field(ge=1)]
    opt: Whole
    max: Whole
    device_memory_bytes: Annotated[Whole, Field(ge=0)]

    @model_validator(mode='after')
    def _ordered(self) -> Profile:
        if not self.min <= self.opt <= self.max:
            raise ValueError('a profile needs min <= opt <= max')
        if min(self.shape) < 1:
            raise ValueError('a profile shape is positive')
        return self


class EngineJson(_Strict):
    schema_version: Literal[1] = 1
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


@dataclass(frozen=True)
class Expected:
    """What the engine is asked to serve now: the loaded model, the library, the card, the settings."""

    model: str
    version: int
    source_sha256: str
    model_json_sha256: str
    safetensors_sha256: str
    trt_version: str
    compute_capability: str
    card_name: str
    precision: str
    shapes: tuple[tuple[int, int], ...]
    max_batch: int
    tf32: bool = True


class EngineRefusalError(Exception):
    """An engine that must not run: which check failed, what was wanted and what the folder holds."""

    def __init__(self, status: str, field: str, expected: str, found: str) -> None:
        self.status, self.field, self.expected, self.found = status, field, expected, found
        super().__init__(f'{status}: {field}: expected {expected}, found {found}')


def canonical_json(value: Any) -> str:
    """Keys sorted, no white space, ASCII only: the text the digest is taken over (strings are printable ASCII
    and numbers are integers by the models above, so every JSON writer agrees on it)."""
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True)


def key_digest(engine: EngineJson) -> str:
    """The SHA-256 (hex) of the canonical JSON of the fields that decide what the plan is."""
    body = engine.model_dump(mode='json')
    keyed = {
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
    return hashlib.sha256(canonical_json(keyed).encode('utf-8')).hexdigest()


def key_name(engine: EngineJson) -> str:
    """The folder name of an engine: the first 16 hex digits of its digest."""
    return key_digest(engine)[:KEY_LENGTH]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def render(engine: EngineJson) -> str:
    """The text of ``engine.json``: indented, keys in field order, one trailing newline."""
    return json.dumps(engine.model_dump(mode='json'), indent=2) + '\n'


def read_engine_json(folder: Path) -> EngineJson:
    """The folder's ``engine.json``; ``EngineRefusalError`` when it is absent, unreadable or of another schema."""
    path = folder / ENGINE_JSON
    try:
        text = path.read_text(encoding='utf-8')
    except FileNotFoundError:
        raise EngineRefusalError('missing', ENGINE_JSON, 'a file', 'absent') from None
    except (OSError, UnicodeDecodeError) as exc:
        raise EngineRefusalError('corrupt', ENGINE_JSON, 'a readable file', str(exc)) from exc
    try:
        document = json.loads(text)
    except ValueError as exc:
        raise EngineRefusalError('corrupt', ENGINE_JSON, 'a JSON document', str(exc)) from exc
    if isinstance(document, dict) and document.get('schema_version') != SCHEMA_VERSION:
        raise EngineRefusalError(
            'stale', 'schema_version', str(SCHEMA_VERSION), repr(document.get('schema_version'))
        )
    try:
        return EngineJson.model_validate(document)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = '.'.join(str(p) for p in first['loc']) or ENGINE_JSON
        raise EngineRefusalError(
            'corrupt', ENGINE_JSON, 'schema 1', f'{where}: {first["msg"]}'
        ) from exc


def _covers(engine: EngineJson, shape: tuple[int, int], max_batch: int) -> bool:
    return any(
        list(shape) == p.shape and p.min <= 1 and p.max >= max_batch for p in engine.profiles
    )


def _profiles_text(engine: EngineJson) -> str:
    return '; '.join(f'{p.shape[0]}x{p.shape[1]} batch {p.min}..={p.max}' for p in engine.profiles)


def check_engine(folder: Path, expected: Expected) -> EngineJson:
    """The engine of ``folder`` when it may serve ``expected``; otherwise the first ``EngineRefusalError``."""
    for name in (ENGINE_JSON, ENGINE_PLAN):
        if not (folder / name).is_file():
            raise EngineRefusalError('missing', name, 'a file', 'absent')
    engine = read_engine_json(folder)
    plan_sha = sha256_file(folder / ENGINE_PLAN)
    if plan_sha != engine.plan_sha256 or (folder / ENGINE_PLAN).stat().st_size != engine.plan_bytes:
        raise EngineRefusalError('corrupt', 'plan_sha256', engine.plan_sha256, plan_sha)
    if folder.name != key_name(engine):
        raise EngineRefusalError('corrupt', 'key', key_name(engine), folder.name)
    for field, wanted, found in (
        ('model', expected.model, engine.model),
        ('version', str(expected.version), str(engine.version)),
        ('model_json_sha256', expected.model_json_sha256, engine.model_json_sha256),
        ('safetensors_sha256', expected.safetensors_sha256, engine.safetensors_sha256),
        ('source_sha256', expected.source_sha256, engine.source_sha256),
        ('trt.version', expected.trt_version, engine.trt.version),
        ('card.compute_capability', expected.compute_capability, engine.card.compute_capability),
        ('card.name', expected.card_name, engine.card.name),
        ('build.precision', expected.precision, engine.build.precision),
        ('build.tf32', str(expected.tf32).lower(), str(engine.build.tf32).lower()),
    ):
        if wanted != found:
            raise EngineRefusalError('stale', field, wanted, found)
    for shape in expected.shapes:
        if not _covers(engine, shape, expected.max_batch):
            wanted = f'{shape[0]}x{shape[1]} batch 1..={expected.max_batch}'
            raise EngineRefusalError('stale', 'profiles', wanted, _profiles_text(engine))
    return engine


@dataclass(frozen=True)
class Verdict:
    """What a model's ``trt/`` folder holds for ``expected``: the current engine, or why none is."""

    current: Path | None
    refusal: EngineRefusalError | None


def verdict(trt_dir: Path, expected: Expected) -> Verdict:
    """The newest current engine under ``trt_dir``; with none, the refusal of the folder that got furthest
    (``missing`` when there is no folder)."""
    folders = sorted(
        (p for p in (trt_dir.iterdir() if trt_dir.is_dir() else []) if _is_key_folder(p)),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    best: EngineRefusalError | None = None
    for folder in folders:
        try:
            check_engine(folder, expected)
        except EngineRefusalError as refusal:
            if best is None or _rank(refusal) > _rank(best):
                best = refusal
        else:
            return Verdict(folder, None)
    return Verdict(None, best or EngineRefusalError('missing', ENGINE_JSON, 'a folder', 'none'))


def _is_key_folder(path: Path) -> bool:
    return path.is_dir() and not path.name.startswith('.')


def _rank(refusal: EngineRefusalError) -> int:
    return CHECK_ORDER.index(refusal.field) if refusal.field in CHECK_ORDER else -1
