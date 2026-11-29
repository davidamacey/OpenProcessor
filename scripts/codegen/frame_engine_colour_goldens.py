"""Goldens for the frame engine's colour counts (lane L-COL, branch ``signals``, output
``colour_counts``).

``src/domain/colours.py`` is the palette: eleven colours, their sRGB prototypes, and the table that
gives every cell of 64 levels per channel its nearest prototype in CIELAB. The engine holds the same
prototypes (``branches/colour_names.rs``). This script writes the names, the prototypes, a digest of
the whole table, and the counts numpy makes of seeded pictures (the pictures of
``frame_engine_signals_goldens.pattern``) and of solid patches, to
``native/frame_engine/tests/golden/colours.json``; ``tests/golden_colours.rs`` holds the engine's
constants, table and ``host_counts`` to them exactly. ``--check`` regenerates in memory and compares
with the file.
"""

from __future__ import annotations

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

OUT = ROOT / 'native' / 'frame_engine' / 'tests' / 'golden' / 'colours.json'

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


def prototype_table() -> tuple[np.ndarray, np.ndarray]:
    """``(lab, owner)``: the Lab of every prototype, and the palette index of its colour."""
    rows = [(rgb, i) for i, c in enumerate(colours.PALETTE) for rgb in c.prototypes]
    return lab_of(np.array([rgb for rgb, _ in rows], dtype=np.float64)), np.array(
        [i for _, i in rows]
    )


@functools.cache
def class_table() -> np.ndarray:
    """The colour index of every 64-level cell: ``uint8`` of ``2 ** 18`` entries, index
    ``(r6 << 12) | (g6 << 6) | b6``. A cell is judged at the whole 8-bit level ``4 * cell + 2``
    (the engine's ``srgb_decode_table`` holds whole levels only); the table is read-only and made
    once; the nearest prototype in Lab by Euclidean distance wins, the first on a tie."""
    n = 1 << colours.TABLE_BITS
    step = 256 // n
    centres = np.arange(n) * step + step // 2
    r, g, b = np.meshgrid(centres, centres, centres, indexing='ij')
    cells = lab_of(np.stack([r.ravel(), g.ravel(), b.ravel()], axis=1))
    protos, owner = prototype_table()
    nearest = np.empty(len(cells), dtype=np.int64)
    for start in range(0, len(cells), 1 << 14):
        part = cells[start : start + (1 << 14)]
        d = ((part[:, None, :] - protos[None, :, :]) ** 2).sum(axis=2)
        nearest[start : start + len(part)] = d.argmin(axis=1)
    table = owner[nearest].astype(np.uint8)
    table.setflags(write=False)
    return table


def counts_of(rgb: np.ndarray, table: np.ndarray) -> list[int]:
    """The pixels of each colour in ``rgb`` (``[h, w, 3]`` ``uint8``) through ``table``: the host
    twin of the device's ``colour_counts``."""
    shift = 8 - colours.TABLE_BITS
    cells = rgb.reshape(-1, 3).astype(np.int64) >> shift
    index = (
        (cells[:, 0] << (2 * colours.TABLE_BITS))
        | (cells[:, 1] << colours.TABLE_BITS)
        | cells[:, 2]
    )
    return np.bincount(table[index], minlength=colours.COUNT).tolist()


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
]


def build() -> dict[str, Any]:
    table = class_table()
    pictures = [
        {'w': w, 'h': h, 'mode': mode, 'counts': counts_of(pattern(w, h, mode), table)}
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
        'prototypes': [
            [f'{r:02x}{g:02x}{b:02x}' for r, g, b in c.prototypes] for c in colours.PALETTE
        ],
        'table_sha256': hashlib.sha256(table.tobytes()).hexdigest(),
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
