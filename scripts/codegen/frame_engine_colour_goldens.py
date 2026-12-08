"""Goldens for the frame engine's colour counts (lane L-COL, branch ``signals``, output
``colour_counts``).

``src/domain/colours.py`` holds the parameters of the ``lch3`` naming model; this script builds its
table (the class of every cell of 64 levels per channel, in numpy: :func:`lch3_classes`), and the
engine holds the same parameters and builds the same table (``branches/colour_names.rs``). The script
writes the names, the parameters, a digest of the whole table, the centre box of every picture size,
and the ``[2, 12]`` counts numpy makes of seeded pictures (the pictures of
``frame_engine_signals_goldens.pattern``) and of solid patches, to
``engine/crates/frame_engine/tests/golden/colours.json``; ``tests/golden_colours.rs`` holds the engine's
constants, table, ``centre_box`` and ``host_counts`` to them exactly. ``--check`` regenerates in memory
and compares with the file.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


# a sibling module, imported the same way when this file runs as a script or is imported by tests;
# the palette is the domain's
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path(__file__).resolve().parents[2]))
from _case_file import run
from frame_engine_signals_goldens import MODES, SIZES, pattern

from src.domain import colours


ROOT = Path(__file__).resolve().parents[2]

OUT = ROOT / 'engine' / 'crates' / 'frame_engine' / 'tests' / 'golden' / 'colours.json'

# CSS Color 4 sample code (conversions.js): sRGB's own D65 matrix, Bradford D65 to D50, D50 white.
_TO_XYZ = np.array(
    [
        [506752 / 1228815, 87881 / 245763, 12673 / 70218],
        [87098 / 409605, 175762 / 245763, 12673 / 175545],
        [7918 / 409605, 87881 / 737289, 1001167 / 1053270],
    ]
)
_D65_TO_D50 = np.array(
    [
        [1.0479297925449969, 0.022946870601609652, -0.05019226628920524],
        [0.02962780877005599, 0.9904344267538799, -0.017073799063418826],
        [-0.009243040646204504, 0.015055191490298152, 0.7518742814281371],
    ]
)
_D50 = np.array([0.3457 / 0.3585, 1.0, (1.0 - 0.3457 - 0.3585) / 0.3585])
_EPSILON = 216 / 24389
_KAPPA = 24389 / 27


def _decode(code: np.ndarray) -> np.ndarray:
    """8-bit sRGB codes to linear light, rounded once to ``f32`` as the engine's
    ``srgb_decode_table`` is, so both sides start from the same numbers."""
    v = code / 255.0
    linear = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    return linear.astype(np.float32).astype(np.float64)


def lab_of(levels: np.ndarray) -> np.ndarray:
    """CIELAB (D50) of 8-bit sRGB ``levels``, shape ``[n, 3]``."""
    xyz = (_decode(np.asarray(levels, dtype=np.float64)) @ _TO_XYZ.T) @ _D65_TO_D50.T / _D50
    f = np.where(xyz > _EPSILON, np.cbrt(xyz), (_KAPPA * xyz + 16) / 116)
    return np.stack(
        [116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], axis=1
    )


@functools.cache
def cell_lch() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(L, C, h)`` of every 64-level cell, ``h`` in degrees ``[0, 360)``. A cell is judged at the
    whole 8-bit level ``4 * cell + 2`` (the engine's ``srgb_decode_table`` holds whole levels only);
    the index is ``(r6 << 12) | (g6 << 6) | b6``."""
    n = 1 << colours.TABLE_BITS
    step = 256 // n
    centres = np.arange(n) * step + step // 2
    r, g, b = np.meshgrid(centres, centres, centres, indexing='ij')
    lab = lab_of(np.stack([r.ravel(), g.ravel(), b.ravel()], axis=1))
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360.0
    return lab[:, 0], chroma, hue


def _sector(h: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Hues in ``[lo, hi)``; the sector may wrap past 360."""
    return (h - lo) % 360.0 < (hi - lo) % 360.0


def lch3_classes(p: colours.Lch3Params) -> np.ndarray:
    """The class of every cell under ``p``: the order of the plan's table (section 2.1), a later rule
    overwriting an earlier one; ``colours.UNNAMED`` for a cell no colour is given to."""
    lum, c, h = cell_lch()
    out = np.full(lum.shape, colours.UNNAMED, dtype=np.uint8)
    pink = _sector(h, p.pink_from, p.red_from)
    red = _sector(h, p.red_from, p.orange_from)
    orange = _sector(h, p.orange_from, p.yellow_from)
    yellow = _sector(h, p.yellow_from, p.green_from)
    green = _sector(h, p.green_from, p.blue_from)
    blue = _sector(h, p.blue_from, p.purple_from)
    purple = _sector(h, p.purple_from, p.pink_from)
    brown = _sector(h, p.brown_from, p.brown_to)

    def put(mask: np.ndarray, name: str) -> None:
        out[mask] = colours.index_of(name)

    put(brown & (lum < p.brown_l) & (c >= p.brown_c) & (c < p.brown_max_c), 'brown')
    put(pink & (c >= p.pink_c) & (lum >= p.pink_min_l), 'pink')
    put(pink & (c >= p.red_c) & (lum < p.pink_min_l), 'red')
    red_ok = (c >= p.red_c) & ((lum <= p.red_max_l) | (c >= p.vivid_c))
    # a dark red below the brown sector (crimson, hue 3 to 25) stays red
    dark_red_ok = (lum >= p.brown_l) | (c >= p.brown_max_c) | (h < p.brown_from)
    put(red & red_ok & dark_red_ok, 'red')
    orange_ok = ((c >= p.orange_c) & (lum >= p.orange_min_l)) | (
        (c >= p.vivid_c) & (lum >= p.orange_vivid_min_l)
    )
    put(orange & orange_ok, 'orange')
    put(yellow & (c >= p.yellow_c) & (lum >= p.yellow_min_l), 'yellow')
    put(yellow & (lum < p.yellow_min_l) & (c >= p.brown_c) & (h >= p.olive_h), 'green')
    put(green & (c >= p.green_c), 'green')
    put(blue & (c >= p.blue_c), 'blue')
    put(purple & (c >= p.purple_c) & (lum >= p.purple_min_l), 'purple')
    dark_violet = purple & (c >= p.purple_c) & (lum < p.purple_min_l)
    put(dark_violet & (h < p.violet_split), 'blue')
    put(dark_violet & (h >= p.violet_split), 'purple')
    neutral = c < p.neutral_c
    put(neutral, 'grey')
    put(neutral & (lum < p.black_l), 'black')
    put(neutral & (lum > p.white_l), 'white')
    put((lum < p.dark_l) & (c < p.dark_c), 'black')
    return out


@functools.cache
def class_table() -> np.ndarray:
    """The class of every 64-level cell under the product's parameters: ``uint8`` of ``2 ** 18``
    entries; read-only and made once."""
    table = lch3_classes(colours.LCH3)
    table.setflags(write=False)
    return table


def centre_box(width: int, height: int) -> tuple[int, int, int, int]:
    """``(x0, x1, y0, y1)`` of the centre box: the middle ``CENTRE`` of each side, ``round(0.2 * side)``
    to ``round(0.8 * side)`` with Python's round (half to even)."""
    margin = (1 - colours.CENTRE) / 2
    return (
        round(margin * width),
        round((1 - margin) * width),
        round(margin * height),
        round((1 - margin) * height),
    )


def counts_of(rgb: np.ndarray, table: np.ndarray) -> list[list[int]]:
    """The pixels of each class in ``rgb`` (``[h, w, 3]`` ``uint8``) through ``table``, whole picture
    then centre box: the host twin of the device's ``colour_counts``, ``[2, 12]``."""
    shift = 8 - colours.TABLE_BITS
    cells = rgb.astype(np.int64) >> shift
    index = (
        (cells[..., 0] << (2 * colours.TABLE_BITS))
        | (cells[..., 1] << colours.TABLE_BITS)
        | cells[..., 2]
    )
    classes = table[index]
    x0, x1, y0, y1 = centre_box(rgb.shape[1], rgb.shape[0])
    return [
        np.bincount(part.ravel(), minlength=colours.CLASSES).tolist()
        for part in (classes, classes[y0:y1, x0:x1])
    ]


#: Picture sizes whose centre box is written: every side from 1 to 40, and some large ones.
CENTRE_SIZES = [(side, side + 3) for side in range(1, 41)] + [
    (2048, 1536),
    (1537, 2049),
    (999, 1001),
]

#: Solid patches: the prototypes' own colours and some that sit near a boundary of two terms.
SOLIDS = [
    (0, 0, 0),
    (255, 255, 255),
    (255, 0, 0),
    (0, 255, 0),
    (0, 0, 255),
    (255, 255, 0),
    (255, 192, 203),
    (139, 69, 19),
    (128, 0, 128),
    (255, 165, 0),
    (90, 90, 90),
    (200, 160, 120),
    (0, 160, 160),
    (255, 120, 150),
    (0xE0, 0xAC, 0x8C),  # skin: unnamed
    (0xF5, 0xF5, 0xDC),  # beige
    (0x00, 0x00, 0x80),  # navy
    (0x80, 0x80, 0x00),  # olive
    (0xF0, 0xF0, 0xF5),  # snow
    (0, 0, 205),  # mediumblue: blue, with pure blue (0, 0, 255) above
    (138, 43, 226),  # blueviolet: purple
    (75, 0, 130),  # indigo: purple
]


def build() -> dict[str, Any]:
    table = class_table()
    pictures = [
        {
            'w': w,
            'h': h,
            'mode': mode,
            'counts': counts_of(pattern(w, h, mode), table),
        }
        for w, h in SIZES
        for mode in MODES
    ]
    solids = [
        {
            'rgb': list(rgb),
            'counts': counts_of(np.tile(np.array(rgb, dtype=np.uint8), (4, 4, 1)), table),
        }
        for rgb in SOLIDS
    ]
    return {
        'generated_by': 'scripts/codegen/frame_engine_colour_goldens.py',
        'numpy': np.__version__,
        'table_bits': colours.TABLE_BITS,
        'names': list(colours.NAMES),
        'params': dataclasses.asdict(colours.LCH3),
        'table_sha256': hashlib.sha256(table.tobytes()).hexdigest(),
        'centre_boxes': [{'w': w, 'h': h, 'box': list(centre_box(w, h))} for w, h in CENTRE_SIZES],
        'pictures': pictures,
        'solids': solids,
    }


def main() -> int:
    return int(
        run(
            None,
            doc=__doc__,
            script='scripts/codegen/frame_engine_colour_goldens.py',
            out=OUT,
            render=lambda: json.dumps(build(), indent=1) + '\n',
        )
    )


if __name__ == '__main__':
    raise SystemExit(main())
