"""The public photos the FP16 AutoCast bake observes, and the digest that names them.

ModelOpt AutoCast keeps a node in FP32 when the value range it observes on the calibration data exceeds
``data_max`` (guide "AutoCast (ONNX)", ModelOpt 0.48.0: "calibration_data ... an NPZ file for a single batch"),
so the data must look like real input: unstructured noise inflates the early activations. The install default is
64 photos: COCO val2017 photos under CC BY 2.0 (COCO licence id 4) whose names and SHA-256s are pinned in
``calibration_photos.tsv``; the export image build fetches them into ``$XDG_CACHE_HOME/openprocessor/calibration_photos``
(``~/.cache`` when unset; Dockerfile, export stage, through ``scripts/datasets``), outside the copied source tree so
the image audit's rule "every file under a copied directory is tracked" holds) and this module refuses a missing or changed one, so an engine is never baked
on a set nobody named. A run may name another directory of public photos (``--calibration-dir``); the two photos
bundled for the converters' checks (``weights/public_photos``) are for tests. The digest of the list (file names and
SHA-256s) is written to ``engine.json``, and an engine baked on another set is stale.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    import numpy as np

SUFFIXES = frozenset({'.jpg', '.jpeg', '.png'})
MAX_PHOTOS = 64
PHOTO_LIST = Path(__file__).with_name('calibration_photos.tsv')
DEFAULT_DIR = (
    Path(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache')
    / 'openprocessor'
    / 'calibration_photos'
)


class CalibrationError(Exception):
    """The calibration photos are absent, unreadable or too many."""


def pinned_photos() -> list[tuple[str, str]]:
    """``(file name, SHA-256)`` of every photo of the install default, from ``calibration_photos.tsv``."""
    rows = []
    for line in PHOTO_LIST.read_text(encoding='utf-8').splitlines():
        if line and not line.startswith('#'):
            name, digest = line.split('\t')[:2]
            rows.append((name, digest))
    return rows


def default_files() -> list[Path]:
    """The install default: every pinned photo, present and byte-for-byte what the list says.

    Raises:
        CalibrationError: A photo is missing or its SHA-256 differs.
    """
    files = []
    for name, digest in pinned_photos():
        path = DEFAULT_DIR / name
        if not path.is_file():
            raise CalibrationError(
                f'{path}: the calibration photo is missing; the export image fetches them when it is built'
            )
        if _file_sha256(path) != digest:
            raise CalibrationError(
                f'{path}: SHA-256 is not the {digest} that {PHOTO_LIST.name} pins'
            )
        files.append(path)
    return files


def calibration_files(directory: Path | None = None, limit: int = MAX_PHOTOS) -> list[Path]:
    """The photos of ``directory`` sorted by name, at most ``limit``; with no directory, the pinned default."""
    if directory is None:
        return default_files()
    files = (
        sorted(p for p in directory.iterdir() if p.suffix.lower() in SUFFIXES)
        if directory.is_dir()
        else []
    )
    if not files:
        raise CalibrationError(f'{directory}: no .jpg or .png calibration photos')
    return files[:limit]


def calibration_sha256(files: list[Path]) -> str:
    """SHA-256 of the list: one ``<sha256 of the file>  <name>`` line per photo, in order."""
    lines = ''.join(f'{_file_sha256(p)}  {p.name}\n' for p in files)
    return hashlib.sha256(lines.encode()).hexdigest()


def load_bgr(files: list[Path]) -> list[np.ndarray]:
    """The photos as ``uint8`` BGR ``[H, W, 3]`` arrays."""
    import cv2

    out = []
    for path in files:
        photo = cv2.imread(str(path))
        if photo is None:
            raise CalibrationError(f'calibration photo {path} cannot be read')
        out.append(photo)
    return out


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
