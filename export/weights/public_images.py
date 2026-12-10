"""The two public COCO val2017 photos every converter's reference check runs on.

Project rule: sample images are public COCO / Open Images files, never a vendor's bundled demo
photos. ``STREET`` has a bus, a car with a readable plate, a motorcycle with a rider and signs; ``FACES`` has two frontal faces. They are bundled in
``public_photos/`` (licence and attribution in its ``README.md``), so a conversion and a promote run on
a worker with no network.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from weights import common


if TYPE_CHECKING:
    import numpy as np

PHOTO_DIR = Path(__file__).resolve().parent / 'public_photos'
NAMES = {'street': '000000206487.jpg', 'faces': '000000286553.jpg'}


def load_bgr() -> dict[str, np.ndarray]:
    """Both photos as ``uint8`` BGR ``[H, W, 3]`` arrays keyed ``street`` and ``faces``."""
    import cv2

    out = {}
    for key, name in NAMES.items():
        path = PHOTO_DIR / name
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise common.ConversionError(f'public image {path} is missing or cannot be read')
        out[key] = bgr
    return out


MAX_CHECK_IMAGES = 8
_SUFFIXES = {'.jpg', '.jpeg', '.png'}


def load_dir_bgr(directory: Path) -> dict[str, np.ndarray]:
    """The caller's own check photos (``.jpg``, ``.jpeg``, ``.png``; the first ``MAX_CHECK_IMAGES`` by name) as
    ``uint8`` BGR arrays keyed by file name, for a model whose classes the public photos do not show."""
    import cv2

    paths = sorted(p for p in directory.iterdir() if p.suffix.lower() in _SUFFIXES)[
        :MAX_CHECK_IMAGES
    ]
    if not paths:
        raise common.ConversionError(f'{directory}: no .jpg or .png check images')
    out = {}
    for path in paths:
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise common.ConversionError(f'check image {path} cannot be read')
        out[path.name] = bgr
    return out
