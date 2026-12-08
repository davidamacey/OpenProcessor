#!/usr/bin/env python3
"""Goldens for the frame engine's quality signals (lane Q1, branch ``signals``).

The branch answers five integers per photo (``quality_sums``): pixels, the Laplacian sum, its sum
of squares, the grey values at or below ``EXPOSURE_LOW`` and those at or above ``EXPOSURE_HIGH``.
This script computes them with numpy from run R5's definitions (``scripts/research/photo_quality/
signals.py``: ``grey_bt601``, the mirrored-border 4-neighbour Laplacian of ``laplacian_variance``,
the exposure thresholds) over seeded pictures and writes them to
``engine/crates/frame_engine/tests/golden/signals.json``. ``tests/golden_signals.rs`` rebuilds the same
pictures from ``pattern`` and holds ``branches::signals::host_sums`` to the numbers exactly.

Every case is at least 2 pixels on each side: R5's ``laplacian_variance`` returns 0.0 below that,
which the sums do not model. ``--check`` regenerates in memory and compares with the file.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
R5_SIGNALS = ROOT / 'scripts' / 'research' / 'photo_quality' / 'signals.py'


def load_r5() -> Any:
    """Run R5's module by path: ``scripts/research`` is no package a codegen script can import."""
    spec = importlib.util.spec_from_file_location('photo_quality_signals', R5_SIGNALS)
    if spec is None or spec.loader is None:
        raise SystemExit(f'cannot load {R5_SIGNALS}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


r5 = load_r5()
OUT = ROOT / 'engine' / 'crates' / 'frame_engine' / 'tests' / 'golden' / 'signals.json'

#: byte of pixel (x, y) channel c, before the mode: hash of the position in 32-bit arithmetic.
PATTERN = (
    '((((x*73856093 ^ y*19349663 ^ c*83492791) & 0xFFFFFFFF) * 2654435761) & 0xFFFFFFFF) >> 24'
)
#: mode -> byte of the picture from the pattern byte v: noise is v, dark keeps v >> 3 (grey
#: mostly at or below 5 in a share of pixels), bright is 255 - (v >> 3).
MODES = ('noise', 'dark', 'bright')
SIZES = [(2048, 96), (2047, 5), (64, 48), (33, 17), (7, 5), (3, 2), (2, 2)]


def pattern(w: int, h: int, mode: str) -> np.ndarray:
    y, x, c = np.meshgrid(
        np.arange(h, dtype=np.uint64),
        np.arange(w, dtype=np.uint64),
        np.arange(3, dtype=np.uint64),
        indexing='ij',
    )
    v = (x * np.uint64(73856093)) ^ (y * np.uint64(19349663)) ^ (c * np.uint64(83492791))
    v = ((v & np.uint64(0xFFFFFFFF)) * np.uint64(2654435761)) & np.uint64(0xFFFFFFFF)
    byte: np.ndarray = (v >> np.uint64(24)).astype(np.uint8)
    out: np.ndarray = byte
    if mode == 'dark':
        out = byte >> 3
    elif mode == 'bright':
        out = np.uint8(255) - (byte >> 3)
    return out


def laplacian(grey: np.ndarray) -> np.ndarray:
    """The mirrored-border 4-neighbour Laplacian of ``r5.laplacian_variance``, as int64."""
    p = np.pad(grey.astype(np.int64), 1, mode='reflect')
    return p[1:-1, :-2] + p[1:-1, 2:] + p[:-2, 1:-1] + p[2:, 1:-1] - 4 * p[1:-1, 1:-1]


def sums(rgb: np.ndarray) -> list[int]:
    """``[pixels, sum, sum of squares, dark, bright]`` of an HxWx3 uint8 picture."""
    grey = r5.grey_bt601(rgb)
    lap = laplacian(grey)
    n, total, squares = lap.size, int(lap.sum()), int((lap * lap).sum())
    # the variance R5 scores is exactly what the three sums reduce to
    assert r5.laplacian_variance(grey) == (n * squares - total * total) / (n * n)
    dark = int((grey <= r5.EXPOSURE_LOW).sum())
    bright = int((grey >= r5.EXPOSURE_HIGH).sum())
    return [n, total, squares, dark, bright]


def build() -> dict[str, Any]:
    cases = [
        {'w': w, 'h': h, 'mode': mode, 'sums': sums(pattern(w, h, mode))}
        for w, h in SIZES
        for mode in MODES
    ]
    return {
        'generated_by': 'scripts/codegen/frame_engine_signals_goldens.py',
        'numpy': np.__version__,
        'pattern': PATTERN,
        'modes': {'noise': 'v', 'dark': 'v >> 3', 'bright': '255 - (v >> 3)'},
        'exposure_low': r5.EXPOSURE_LOW,
        'exposure_high': r5.EXPOSURE_HIGH,
        'order': ['pixels', 'laplacian_sum', 'laplacian_squares', 'dark', 'bright'],
        'cases': cases,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='compare with the committed file')
    args = parser.parse_args()
    text = json.dumps(build(), indent=1) + '\n'
    if args.check:
        if not OUT.exists() or OUT.read_text() != text:
            print(f'{OUT.relative_to(ROOT)} is stale: run {Path(__file__).name}', file=sys.stderr)
            return 1
        return 0
    OUT.write_text(text)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
