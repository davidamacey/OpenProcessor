"""Step QD0 of plan 17 (section 6): the truth classes of the ``faces_soft`` rule on WIDER FACE validation.

    python -m scripts.research.photo_quality.focus_qd0 truth --wider WIDER_DIR [--out COUNTS.json]

``WIDER_DIR`` holds ``wider_face_split/wider_face_val_bbx_gt.txt`` and ``WIDER_val/images``. Each face line is
``x y w h blur expression illumination invalid occlusion pose`` (``wider_face_split/readme.txt``: blur 0 clear,
1 normal, 2 heavy; occlusion 0 none). Sizes are on the 1,024 pixel picture the engine measures
(``src.domain.quality_signals.fitted_size``); a face's side is the shorter side of its box.

Truth, as registered:

- faces counted: valid (``invalid`` 0) and not occluded (``occlusion`` 0);
- main faces: counted faces whose side is at least ``MAIN_FACE_SHARE`` (0.5) of the largest counted face and at
  least 64 px (section 3.4's rule, ``src.domain.face_expressions``);
- positive ("the focus missed the faces"): every main face blur 2 and at least one other counted face of at
  least 32 px blur 0;
- negative (a) sharp faces: every main face blur 0; negative (b) soft everywhere: every valid face blur 2;
- a photo with no main face, or that fits none of these, is left out.

The rule is scored (``SOFT_Q`` fitted per half, 5 seeds, both directions) only when each half can hold at least
100 positives; fewer means the row cannot be scored and takes the fail branch, which this command reports. The
output is numbers only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


MIN_MAIN_PX = 64
MIN_OTHER_PX = 32
MIN_POSITIVES_PER_HALF = 100
BLUR, INVALID, OCCLUSION = 4, 7, 8


def classify(faces: np.ndarray, scale: float) -> str | None:
    """The truth class of one photo's WIDER face rows (``[n, 10]``) at ``scale`` to the 1,024 picture."""
    from src.domain.face_expressions import MAIN_FACE_SHARE

    valid = faces[faces[:, INVALID] == 0] if len(faces) else faces
    if not len(valid):
        return None
    counted = valid[valid[:, OCCLUSION] == 0]
    if not len(counted):
        return None
    side = np.minimum(counted[:, 2], counted[:, 3]) * scale
    main = (side >= MAIN_FACE_SHARE * side.max()) & (side >= MIN_MAIN_PX)
    if not main.any():
        return None
    main_blur = counted[main, BLUR]
    sharp_other = (counted[~main, BLUR] == 0) & (side[~main] >= MIN_OTHER_PX)
    if (main_blur == 2).all() and sharp_other.any():
        return 'positive'
    if (main_blur == 0).all():
        return 'sharp_faces'
    if (valid[:, BLUR] == 2).all():
        return 'soft_everywhere'
    return None


def truth(wider: Path) -> dict[str, Any]:
    from PIL import Image

    from scripts.native_parity.real_faces import _wider_annotations
    from src.domain.quality_signals import LONG_EDGE

    counts = {'positive': 0, 'sharp_faces': 0, 'soft_everywhere': 0, 'left_out': 0}
    rows = _wider_annotations(wider / 'wider_face_split')
    for name, faces in rows:
        with Image.open(wider / 'WIDER_val' / 'images' / name) as img:
            w, h = img.size
        cls = classify(faces, min(1.0, LONG_EDGE / max(w, h)))
        counts[cls or 'left_out'] += 1
    per_half = counts['positive'] // 2
    scorable = per_half >= MIN_POSITIVES_PER_HALF
    return {
        'photos': len(rows),
        'counts': counts,
        'positives_per_half': per_half,
        'scorable': scorable,
        'verdict': 'scorable'
        if scorable
        else 'cannot be scored: fewer than 100 positives in a half',
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    tr = sub.add_parser('truth')
    tr.add_argument('--wider', type=Path, required=True)
    tr.add_argument('--out', type=Path, default=None)
    args = ap.parse_args(argv)
    result = truth(args.wider)
    text = json.dumps(result, indent=1, sort_keys=True)
    if args.out is not None:
        args.out.write_text(text)
    sys.stdout.write(text + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
