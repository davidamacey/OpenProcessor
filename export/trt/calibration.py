"""The public photos the FP16 AutoCast bake observes, and the digest that names them.

ModelOpt AutoCast keeps a node in FP32 when the value range it observes on the calibration data exceeds
``data_max`` (guide "AutoCast (ONNX)", ModelOpt 0.48.0: "calibration_data ... an NPZ file for a single batch"),
so the data must look like real input: unstructured noise inflates the early activations. The default set is
the two public COCO val2017 photos bundled for the converters' checks (``weights/public_photos``); a run may
name a larger public set (the 64-photo COCO pin of the detector study). The digest of the list (file names and
SHA-256s) is written to ``engine.json`` so an engine says which photos it was calibrated on.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

from weights import public_images


if TYPE_CHECKING:
    from pathlib import Path

    import numpy as np

SUFFIXES = frozenset({'.jpg', '.jpeg', '.png'})
MAX_PHOTOS = 64


class CalibrationError(Exception):
    """The calibration photos are absent, unreadable or too many."""


def calibration_files(directory: Path | None = None, limit: int = MAX_PHOTOS) -> list[Path]:
    """The photos of ``directory`` (default: the bundled public photos), sorted by name, at most ``limit``."""
    folder = directory or public_images.PHOTO_DIR
    files = (
        sorted(p for p in folder.iterdir() if p.suffix.lower() in SUFFIXES)
        if folder.is_dir()
        else []
    )
    if not files:
        raise CalibrationError(f'{folder}: no .jpg or .png calibration photos')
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
