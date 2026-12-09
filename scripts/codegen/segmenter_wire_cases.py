#!/usr/bin/env python3
"""Cases the Rust segmenter (``engine/crates/op_segment``, ``op_segmenter``) is held to.

Writes ``contracts/json/segmenter_wire_cases.json``:

* ``limits`` and ``health_keys``: the numbers and the ``GET /health`` keys of the wire contract the
  callers (``src/services/detection/segmenter_http.py``) depend on.
* ``bbox_cases``: a pixel box and the normalized, clamped, corner-ordered box the service answers,
  or ``null`` for a degenerate box that is dropped. These are the card's rules (v0.8.0 card S2), not the
  Python guess of ``_bbox_to_norm``, so they are literals here.
* ``mask_goldens``: masks (run-length coded, row-major, alternating runs of 0 and 1 starting with 0)
  with the rectangularity and the simplified largest outer contour that the Python service computed
  (``docker/segmenter/sam3_backend.py``: ``_rectangularity`` and ``mask_polygon``, OpenCV
  ``findContours`` and ``approxPolyDP``). The Rust port must give a polygon whose area IoU against the
  golden is at least 0.99 (``op_segment/tests/polygon_goldens.rs``).

The goldens are produced from the Python functions once. When the Python segmenter is deleted (card
S5b), delete this generator and its pre-commit hook in the same change; the committed file stays and
the Rust tests keep guarding it.

Usage:

    .venv/bin/python scripts/codegen/segmenter_wire_cases.py          # write
    .venv/bin/python scripts/codegen/segmenter_wire_cases.py --check  # drift check
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import _case_file


if TYPE_CHECKING:
    import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'contracts' / 'json' / 'segmenter_wire_cases.json'
SCRIPT = 'scripts/codegen/segmenter_wire_cases.py'

LIMITS = {
    'default_max_candidates': 4,
    'default_min_score': 0.5,
    'max_candidates': 128,
    'max_polygon_points': 256,
    'max_prompts': 32,
}
HEALTH_KEYS = [
    'status',
    'reason',
    'model',
    'device',
    'loaded',
    'instances',
    'max_candidates',
    'default_min_score',
]
BBOX_CASES: list[dict[str, Any]] = [
    {'name': 'inside', 'width': 200, 'height': 100, 'bbox_px': [20, 10, 100, 50], 'bbox_norm': [0.1, 0.1, 0.5, 0.5]},
    {'name': 'swapped corners', 'width': 200, 'height': 100, 'bbox_px': [100, 50, 20, 10], 'bbox_norm': [0.1, 0.1, 0.5, 0.5]},
    {'name': 'clamped low', 'width': 200, 'height': 100, 'bbox_px': [-20, -10, 100, 50], 'bbox_norm': [0.0, 0.0, 0.5, 0.5]},
    {'name': 'clamped high', 'width': 200, 'height': 100, 'bbox_px': [100, 50, 260, 130], 'bbox_norm': [0.5, 0.5, 1.0, 1.0]},
    {'name': 'whole image', 'width': 64, 'height': 48, 'bbox_px': [0, 0, 64, 48], 'bbox_norm': [0.0, 0.0, 1.0, 1.0]},
    {'name': 'small box in a small image', 'width': 1, 'height': 1, 'bbox_px': [0.0, 0.0, 1.0, 1.0], 'bbox_norm': [0.0, 0.0, 1.0, 1.0]},
    {'name': 'zero width', 'width': 200, 'height': 100, 'bbox_px': [50, 10, 50, 50], 'bbox_norm': None},
    {'name': 'zero height', 'width': 200, 'height': 100, 'bbox_px': [20, 30, 100, 30], 'bbox_norm': None},
    {'name': 'outside the image', 'width': 200, 'height': 100, 'bbox_px': [220, 10, 260, 50], 'bbox_norm': None},
    {'name': 'collapsed by the clamp', 'width': 200, 'height': 100, 'bbox_px': [-30, -30, -5, -5], 'bbox_norm': None},
]  # fmt: skip


def _rle(mask: np.ndarray) -> list[int]:
    """Alternating run lengths over the row-major mask, starting with a run of zeros."""
    flat = [int(v) for v in mask.reshape(-1)]
    runs: list[int] = []
    current, length = 0, 0
    for value in flat:
        if value == current:
            length += 1
        else:
            runs.append(length)
            current, length = value, 1
    runs.append(length)
    return runs


def _masks() -> list[tuple[str, np.ndarray]]:
    import numpy as np

    def canvas(width: int, height: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        yy, xx = np.mgrid[0:height, 0:width]
        return np.zeros((height, width), dtype=np.uint8), xx, yy

    out: list[tuple[str, np.ndarray]] = []

    m, xx, yy = canvas(80, 60)
    m[(xx >= 10) & (xx < 70) & (yy >= 8) & (yy < 52)] = 1
    out.append(('rectangle', m))

    m, xx, yy = canvas(120, 100)
    m[((xx - 60) / 50.0) ** 2 + ((yy - 50) / 38.0) ** 2 <= 1.0] = 1
    out.append(('ellipse', m))

    m, xx, yy = canvas(100, 100)
    m[(xx >= 12) & (xx < 40) & (yy >= 10) & (yy < 90)] = 1
    m[(xx >= 12) & (xx < 88) & (yy >= 62) & (yy < 90)] = 1
    out.append(('l shape', m))

    m, xx, yy = canvas(100, 100)
    r2 = (xx - 50) ** 2 + (yy - 50) ** 2
    m[(r2 <= 42**2) & (r2 >= 18**2)] = 1
    out.append(('ring with a hole', m))

    m, xx, yy = canvas(140, 100)
    m[((xx - 45) / 36.0) ** 2 + ((yy - 50) / 30.0) ** 2 <= 1.0] = 1
    m[(xx - 112) ** 2 + (yy - 30) ** 2 <= 14**2] = 1
    out.append(('two blobs', m))

    m, xx, yy = canvas(100, 100)
    m[(yy >= 10) & (yy < 90) & (xx >= 10) & (xx <= 10 + (yy - 10))] = 1
    out.append(('diagonal triangle', m))

    rng = np.random.default_rng(7)
    harmonics = rng.uniform(-1.0, 1.0, size=(6, 2))
    m, xx, yy = canvas(192, 192)
    angle = np.arctan2(yy - 96, xx - 96)
    radius = 62.0 + sum(
        (6.0 / (k + 1)) * (a * np.cos((k + 2) * angle) + b * np.sin((k + 2) * angle))
        for k, (a, b) in enumerate(harmonics)
    )
    m[np.hypot(xx - 96, yy - 96) <= radius] = 1
    out.append(('ragged blob', m))

    m, xx, yy = canvas(256, 256)
    angle = np.arctan2(yy - 128, xx - 128)
    wobble = 90.0 + 14.0 * np.sin(23 * angle) + 7.0 * np.cos(41 * angle)
    m[np.hypot(xx - 128, yy - 128) <= wobble] = 1
    out.append(('serrated disk', m))

    m, _, _ = canvas(16, 16)
    m[7, 7] = 1
    out.append(('single pixel', m))

    m, _, _ = canvas(16, 16)
    out.append(('empty', m))

    m, _, _ = canvas(60, 20)
    m[10, 5:55] = 1
    out.append(('one pixel line', m))
    return out


def _backend() -> Any:
    sys.path.insert(0, str(ROOT / 'docker' / 'segmenter'))
    try:
        return importlib.import_module('sam3_backend')
    finally:
        sys.path.pop(0)


def render() -> str:
    backend = _backend()
    goldens = []
    for name, mask in _masks():
        height, width = mask.shape
        polygon = backend.mask_polygon(mask.astype('float32'))
        goldens.append(
            {
                'name': name,
                'width': width,
                'height': height,
                'rle': _rle(mask),
                'mask_iou': backend._rectangularity(mask.astype('float32')),
                'polygon': None if polygon is None else [[x, y] for x, y in polygon],
            }
        )
    document = {
        'generated_by': SCRIPT,
        'limits': LIMITS,
        'health_keys': HEALTH_KEYS,
        'bbox_cases': BBOX_CASES,
        'mask_goldens': goldens,
    }
    return json.dumps(document, indent=1, sort_keys=True, ensure_ascii=False) + '\n'


def main(argv: list[str] | None = None) -> int:
    return int(_case_file.run(argv, doc=__doc__, script=SCRIPT, out=OUT, render=render))


if __name__ == '__main__':
    raise SystemExit(main())
