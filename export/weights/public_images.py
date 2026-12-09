"""The two public COCO val2017 photos every converter's reference check runs on.

Project rule: sample images are public COCO / Open Images files, never a vendor's bundled demo
photos. ``STREET`` has a bus and readable text; ``FACES`` has two frontal faces. They are fetched once
into a temp-dir cache by the one fetcher the demo and the smoke test use.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from scripts.datasets.fetch_test_images import FACES_IMAGE, STREET_IMAGE, fetch
from weights import common


if TYPE_CHECKING:
    import numpy as np

CACHE_DIR = Path(tempfile.gettempdir()) / 'op_public_images'
NAMES = {'street': STREET_IMAGE, 'faces': FACES_IMAGE}


def load_bgr() -> dict[str, np.ndarray]:
    """Both photos as ``uint8`` BGR ``[H, W, 3]`` arrays keyed ``street`` and ``faces``."""
    import cv2

    paths = {Path(p).name: Path(p) for p in fetch(CACHE_DIR)}
    out = {}
    for key, name in NAMES.items():
        bgr = cv2.imread(str(paths[name]))
        if bgr is None:
            raise common.ConversionError(f'public image {paths[name]} cannot be read')
        out[key] = bgr
    return out
