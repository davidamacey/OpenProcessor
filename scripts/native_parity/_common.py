"""Shared by the native parity scripts: paths, the gate profile, the reference manifest, array files.

Standard library and numpy only, so every script's ``--help`` and the unit tests run without
onnxruntime or torch (those are imported inside the functions that need them). Array files are
``.npz`` archives written with a fixed member timestamp and sorted member names, so the same arrays
always give the same bytes (the "ORT golden reproduces byte for byte" gate of plan section 9).

Plan: docs/design/v080_rust/00_plan.md section 7 (the parity ladder), card P0.5.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np


REPO = Path(__file__).resolve().parents[2]
PROFILE_PATH = REPO / 'scripts' / 'bench' / 'parity_gates.json'
MANIFEST_PATH = REPO / 'tests' / 'native' / 'reference_manifest.json'
NATIVE_PROFILE = 'native'
MANIFEST_SCHEMA = 1
_FIXED_STAMP = (1980, 1, 1, 0, 0, 0)


class GateInputError(ValueError):
    """The gate cannot judge: a metric, file, array or profile entry is missing or malformed.

    Always an error exit, never a pass.
    """


def parse_hw(text: str) -> tuple[int, int]:
    """``'384x640'`` as ``(height, width)``; two positive integers or a :class:`GateInputError`."""
    parts = text.lower().split('x')
    try:
        height, width = (int(p) for p in parts)
    except ValueError:
        height = width = 0
    if len(parts) != 2 or height <= 0 or width <= 0:
        raise GateInputError(f'a size is HxW with two positive integers, not {text!r}')
    return height, width


def sha256_array(array: np.ndarray) -> str:
    """Hash of dtype, shape and C-order bytes: two equal-valued arrays of different dtype differ."""
    arr = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(f'{arr.dtype.str}{arr.shape}'.encode())
    digest.update(arr.tobytes())
    return digest.hexdigest()


def save_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Write ``arrays`` as an uncompressed ``.npz`` whose bytes depend only on the arrays."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_STORED) as zf:
        for name in sorted(arrays):
            buf = io.BytesIO()
            np.save(buf, np.asarray(arrays[name]), allow_pickle=False)
            info = zipfile.ZipInfo(f'{name}.npy', date_time=_FIXED_STAMP)
            info.external_attr = 0o644 << 16
            zf.writestr(info, buf.getvalue())


def load_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise GateInputError(f'array file not found: {path}')
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def write_json(path: Path, doc: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + '\n', encoding='utf-8')


def load_profile(path: Path = PROFILE_PATH, name: str = NATIVE_PROFILE) -> dict[str, Any]:
    try:
        doc = json.loads(path.read_text(encoding='utf-8'))
        profile = doc['profiles'][name]
    except (OSError, ValueError, KeyError) as exc:
        raise GateInputError(f'gate profile {name!r} unreadable in {path}: {exc}') from exc
    if not isinstance(profile, dict) or not isinstance(profile.get('checks'), list):
        raise GateInputError(f'gate profile {name!r} has no checks list')
    return profile


def validate_reference_manifest(doc: Any) -> None:
    """Raise ``GateInputError`` unless ``doc`` is a well-formed reference manifest (schema 1).

    ``sets`` maps a set name to ``{"source", "count", "entries"}``; an entry is
    ``{"id", "sha256", "dtype", "shape"}``. The arrays themselves live under
    ``artifacts_local/native_runtime/reference/`` and are never tracked.
    """
    if not isinstance(doc, dict) or doc.get('schema') != MANIFEST_SCHEMA:
        raise GateInputError(f'reference manifest schema must be {MANIFEST_SCHEMA}')
    sets = doc.get('sets')
    if not isinstance(sets, dict):
        raise GateInputError('reference manifest needs a "sets" object')
    for name, body in sets.items():
        if not isinstance(body, dict) or not isinstance(body.get('source'), str):
            raise GateInputError(f'set {name!r}: "source" must be a string')
        entries = body.get('entries')
        if not isinstance(entries, list) or body.get('count') != len(entries):
            raise GateInputError(f'set {name!r}: "count" must equal the number of entries')
        seen: set[str] = set()
        for entry in entries:
            _validate_entry(name, entry, seen)


def _validate_entry(set_name: str, entry: Any, seen: set[str]) -> None:
    if not isinstance(entry, dict):
        raise GateInputError(f'set {set_name!r}: an entry is not an object')
    ident = entry.get('id')
    digest = entry.get('sha256')
    if not isinstance(ident, str) or ident in seen:
        raise GateInputError(f'set {set_name!r}: entry id missing or repeated: {ident!r}')
    seen.add(ident)
    if not isinstance(digest, str) or len(digest) != 64:
        raise GateInputError(f'set {set_name!r}: entry {ident!r} needs a 64-hex sha256')
    if not isinstance(entry.get('dtype'), str) or not isinstance(entry.get('shape'), list):
        raise GateInputError(f'set {set_name!r}: entry {ident!r} needs dtype and shape')
