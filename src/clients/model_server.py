"""Which server holds a model: the frame engine or Triton (v0.8.0, while each family is gated).

The one place that decides. ``OP_FRAME_ENGINE_NATIVE_FAMILIES`` (the engine's own setting,
``engine/crates/frame_engine/src/models/config.rs``) names the model families the engine serves
in process; a model of one of them is loaded, readied, unloaded, measured and, for the text towers,
inferred on the engine's gRPC front (KServe v2 with the model repository extension). Every other
model stays on Triton until the switch deletes it.

A model's family is the ``architecture`` its ``model.json`` names, never its name (a promoted model
has any name): the engine decides the same way (``Family::of_architecture`` in
``engine/crates/frame_engine/src/models/families.rs``, which :func:`family_of_architecture` mirrors;
``tests/clients/test_model_server.py`` keeps the two equal). A model with no ``model.json`` is not
a native model. A ``model.json`` that is set and cannot be read refuses the call
(:class:`ModelFamilyError`), because routing a native model to Triton, or the other way round,
would fail later with a worse reason.

Nothing is read while no family is named: the default install never touches the repository here.
"""

from __future__ import annotations

import json
import time
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Final

from src.config.env import EnvError, env_str
from src.config.frame_engine import frame_engine_url
from src.config.model_repo import model_repo_dir


if TYPE_CHECKING:
    from pathlib import Path

NATIVE_FAMILIES_ENV: Final = 'OP_FRAME_ENGINE_NATIVE_FAMILIES'
FAMILIES: Final = ('yolo', 'pe', 'clip', 'plate', 'faces', 'ocr')
#: The largest ``model.json`` read: a manifest lists every tensor with its hash (about 100 bytes each).
MAX_MANIFEST_BYTES: Final = 8 * 1024 * 1024
#: How long a model's family is trusted before ``model.json`` is read again, so a model promoted again
#: under the same name is followed.
FAMILY_TTL_S: Final = 30.0

_family_cache: dict[tuple[str, str], tuple[float, str | None]] = {}


class ModelServer(StrEnum):
    ENGINE = 'engine'
    TRITON = 'triton'


class ModelFamilyError(RuntimeError):
    """A model's ``model.json`` exists and says no family (unreadable, not JSON, no architecture)."""


def native_families() -> frozenset[str]:
    """The families of ``OP_FRAME_ENGINE_NATIVE_FAMILIES``; empty when it is unset. An unknown name,
    an empty entry or a repeated one raises ``EnvError`` naming the variable, as the engine refuses
    the same value at start."""
    raw = env_str(NATIVE_FAMILIES_ENV)
    if not raw:
        return frozenset()
    chosen: list[str] = []
    for part in raw.split(','):
        name = part.strip()
        if name not in FAMILIES:
            why = 'an empty entry' if not name else f'{name!r} is not a family'
            raise EnvError(
                NATIVE_FAMILIES_ENV, raw, f'{why}; a comma-separated list of {", ".join(FAMILIES)}'
            )
        if name in chosen:
            raise EnvError(NATIVE_FAMILIES_ENV, raw, f'{name!r} is listed twice')
        chosen.append(name)
    return frozenset(chosen)


def family_of_architecture(architecture: str) -> str | None:
    """The family of a ``model.json`` architecture, ``None`` when no family serves it."""
    if architecture.startswith('yolo'):
        return 'yolo'
    return {
        'pe': 'pe',
        'mobileclip': 'clip',
        'clip_text': 'clip',
        'cct': 'plate',
        'scrfd': 'faces',
        'iresnet': 'faces',
        'ppocr_det': 'ocr',
        'ppocr_rec': 'ocr',
    }.get(architecture)


def _manifest_path(repo: Path, name: str) -> Path | None:
    """``<repo>/<name>/<latest numeric version>/model.json`` when it exists (the engine loads the latest)."""
    folder = repo / name
    versions = (
        sorted(int(p.name) for p in folder.iterdir() if p.is_dir() and p.name.isdecimal())
        if folder.is_dir()
        else []
    )
    if not versions:
        return None
    path = folder / str(versions[-1]) / 'model.json'
    return path if path.is_file() else None


def _read_family(repo: Path, name: str) -> str | None:
    path = _manifest_path(repo, name)
    if path is None:
        return None
    try:
        if path.stat().st_size > MAX_MANIFEST_BYTES:
            msg = f'{path} is larger than {MAX_MANIFEST_BYTES} bytes'
            raise ModelFamilyError(msg)
        manifest: Any = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        msg = f'cannot read the family of {name!r} from {path}: {exc}'
        raise ModelFamilyError(msg) from exc
    architecture = manifest.get('architecture') if isinstance(manifest, dict) else None
    if not isinstance(architecture, str) or not architecture:
        msg = f'{path} names no architecture'
        raise ModelFamilyError(msg)
    return family_of_architecture(architecture)


def model_family(name: str) -> str | None:
    """The family of the repository model ``name``, ``None`` when it has no ``model.json`` or no
    family serves its architecture. Cached for :data:`FAMILY_TTL_S`."""
    repo = model_repo_dir()
    key = (str(repo), name)
    now = time.monotonic()
    hit = _family_cache.get(key)
    if hit is not None and hit[0] > now:
        return hit[1]
    family = _read_family(repo, name)
    _family_cache[key] = (now + FAMILY_TTL_S, family)
    return family


def forget_family(name: str) -> None:
    """Drop the cached family of ``name`` in every repository: a model whose ``model.json`` was just
    placed, replaced or removed is read again, not after :data:`FAMILY_TTL_S`."""
    for key in [k for k in _family_cache if k[1] == name]:
        del _family_cache[key]


def server_for(model_name: str) -> ModelServer:
    """The server that serves ``model_name`` now: the engine when its family is native, else Triton."""
    families = native_families()
    if not families:
        return ModelServer.TRITON
    return ModelServer.ENGINE if model_family(model_name) in families else ModelServer.TRITON


def engine_url_for(*model_names: str) -> str | None:
    """The engine's gRPC address when every model named is native, ``None`` when none is (the caller
    then routes to Triton as before). A mix raises: one call goes to one server.

    Raises:
        ModelFamilyError: a model's ``model.json`` cannot be read.
        ValueError: some of the models are native and some are not.
    """
    native = [server_for(name) is ModelServer.ENGINE for name in model_names]
    if not any(native):
        return None
    if not all(native):
        msg = (
            f'models {", ".join(model_names)} are served by different servers; one call goes to one'
        )
        raise ValueError(msg)
    return frame_engine_url()
