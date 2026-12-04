"""Colour-naming models as functions of the 64-level table cell (what the engine can tabulate).

Every model answers, for each of the ``2 ** 18`` cells of ``src/domain/colours.py``'s table (judged at
the whole level ``4 * cell + 2``, as the engine's table is), one of the eleven palette indexes. The
engine classifies a pixel by one table read, so any of these models costs the engine nothing more
than the current one: only the table it builds changes.

* ``current``: the nearest of the CSS-named prototypes in CIELAB, the product's table before ``lch3``
  shipped (its prototypes are kept here, in :data:`CURRENT_PROTOTYPES`, as the research baseline).
* ``lch3``: the product's model; its parameters are ``src/domain/colours.py``'s and its table
  ``scripts/codegen/frame_engine_colour_goldens.lch3_classes``. Only the research weights live here.
* ``lch``: a parametric model in CIE LCh (CSS Color 4 section 9, https://www.w3.org/TR/css-color-4/#lab-colors),
  laid out like Benavente, Vanrell and Baldrich, "Parametric fuzzy sets for automatic color naming",
  JOSA A 25(10) 2008: an achromatic centre (black, grey, white split by lightness) inside a chroma
  floor, and chromatic categories as hue sectors whose split depends on the lightness plane (brown
  is the dark plane of the orange-red sectors, pink the light plane of the red sector). It is a crisp
  version (the arg-max of fuzzy sets is a partition): the published sigmoid parameters of that paper
  could not be retrieved (the authors' server refused the connection on 2026-12-03), so the
  boundaries are our own, set from the LCh of the CSS named colours the current palette uses and
  tuned on the first half of the truth set only (``evaluate.py``).

LCh here is of CIELAB D50 (the CSS Color 4 sample code: D65 matrix, Bradford to D50), the same Lab
the current table is built in.
"""

from __future__ import annotations

import functools
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts' / 'codegen'))
sys.path.insert(1, str(ROOT))

from frame_engine_colour_goldens import (  # the product's own table and Lab
    cell_lch,
    lab_of,
    lch3_classes,
)

from src.domain import colours


NAMES = colours.NAMES
IDX = {n: i for i, n in enumerate(NAMES)}
NEUTRAL = np.array([c.neutral for c in colours.PALETTE])
CELLS = 1 << (3 * colours.TABLE_BITS)


#: The CSS-named prototypes (sRGB, ``0xRRGGBB``) of the nearest-prototype table the product used before
#: ``lch3``, in palette order: the baseline the research rules ``a_current`` to ``e_lch2`` were scored on.
CURRENT_PROTOTYPES: tuple[tuple[int, ...], ...] = (
    (0x000000, 0x1C1C1C),
    (0xFFFFFF, 0xF5F5F5),
    (0x808080, 0xA9A9A9, 0x696969, 0xC0C0C0, 0xDCDCDC),
    (0xFF0000, 0xDC143C, 0xB22222, 0x8B0000, 0x800000),
    (0xFFA500, 0xFF8C00, 0xFF4500),
    (0xFFFF00, 0xFFD700, 0xF0E68C),
    (0x008000, 0x32CD32, 0x228B22, 0x006400, 0x6B8E23, 0x2E8B57, 0x9ACD32, 0x90EE90),
    (0x0000FF, 0x4169E1, 0x1E90FF, 0x87CEEB, 0x000080, 0x4682B4, 0xADD8E6, 0x008080, 0x00BFFF),
    (0x800080, 0x9400D3, 0x9370DB, 0x4B0082, 0xDA70D6),
    (0xFFC0CB, 0xFF69B4, 0xFF1493, 0xFFB6C1),
    (0xA52A2A, 0x8B4513, 0xA0522D, 0xD2691E, 0xCD853F, 0xD2B48C),
)


@functools.cache
def _current_table() -> np.ndarray:
    """Every cell's nearest prototype in Lab (Euclidean, the first on a tie)."""
    rows = [
        ((p >> 16, (p >> 8) & 255, p & 255), i)
        for i, protos in enumerate(CURRENT_PROTOTYPES)
        for p in protos
    ]
    protos = lab_of(np.array([rgb for rgb, _ in rows], dtype=np.float64))
    owner = np.array([i for _, i in rows])
    n = 1 << colours.TABLE_BITS
    step = 256 // n
    centres = np.arange(n) * step + step // 2
    r, g, b = np.meshgrid(centres, centres, centres, indexing='ij')
    cells = lab_of(np.stack([r.ravel(), g.ravel(), b.ravel()], axis=1))
    nearest = np.empty(len(cells), dtype=np.int64)
    for start in range(0, len(cells), 1 << 14):
        part = cells[start : start + (1 << 14)]
        nearest[start : start + len(part)] = (
            ((part[:, None, :] - protos[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
        )
    return owner[nearest].astype(np.uint8)


def current() -> np.ndarray:
    return _current_table()


@dataclass(frozen=True)
class LchParams:
    """The boundaries of the ``lch`` model (degrees of hue, CIELAB L and C)."""

    chroma_floor: float = 12.0
    """Below this chroma a cell is achromatic."""
    black_l: float = 22.0
    white_l: float = 88.0
    dark_l: float = 10.0
    """Below this lightness every cell is black, whatever its chroma."""
    red_from: float = 12.0
    orange_from: float = 47.0
    yellow_from: float = 78.0
    green_from: float = 108.0
    blue_from: float = 190.0
    purple_from: float = 292.0
    pink_from: float = 342.0
    brown_l: float = 52.0
    """Red-to-yellow hues darker than this are brown."""
    brown_red_c: float = 55.0
    """A dark red hue is brown only below this chroma (maroon stays red)."""
    pink_l: float = 66.0
    """Red hues lighter than this are pink."""
    yellow_l: float = 62.0
    """Yellow hues darker than this are olive: green above ``olive_h``, else brown."""
    olive_h: float = 92.0


def lch(p: LchParams = LchParams()) -> np.ndarray:
    lum, chroma, hue = cell_lch()
    out = np.full(CELLS, IDX['grey'], dtype=np.uint8)
    achro = chroma < p.chroma_floor
    out[achro & (lum < p.black_l)] = IDX['black']
    out[achro & (lum > p.white_l)] = IDX['white']
    chromatic = ~achro
    h = hue

    def put(mask: np.ndarray, name: str) -> None:
        out[chromatic & mask] = IDX[name]

    pinkish = (h >= p.pink_from) | (h < p.red_from)
    red = (h >= p.red_from) & (h < p.orange_from)
    orange = (h >= p.orange_from) & (h < p.yellow_from)
    yellow = (h >= p.yellow_from) & (h < p.green_from)
    put(pinkish, 'pink')
    put(red, 'red')
    put(orange, 'orange')
    put(yellow, 'yellow')
    put((h >= p.green_from) & (h < p.blue_from), 'green')
    put((h >= p.blue_from) & (h < p.purple_from), 'blue')
    put((h >= p.purple_from) & (h < p.pink_from), 'purple')
    # the lightness planes: dark red-to-orange is brown, light red is pink, dark yellow is olive
    put(pinkish & (lum < p.brown_l * 0.8), 'red')
    put(red & (lum > p.pink_l), 'pink')
    put(red & (lum < p.brown_l) & (chroma < p.brown_red_c), 'brown')
    put(orange & (lum < p.brown_l + 8), 'brown')
    put(yellow & (lum < p.yellow_l) & (h < p.olive_h), 'brown')
    put(yellow & (lum < p.yellow_l) & (h >= p.olive_h), 'green')
    out[lum < p.dark_l] = IDX['black']
    return out


#: The class of a cell no colour is given to (muted, skin-like or beige cells in ``lch2``).
NONE = len(NAMES)


@dataclass(frozen=True)
class Lch2Params:
    """``lch2``: ``lch`` with per-category chroma floors and an unnamed class.

    What changed against ``lch`` comes from what the first judge pass rejected (``judged_stats.py``
    prints the per-colour statistics): rejected pink was skin and peach (hue 20-35, chroma under
    30), rejected yellow was cream and beige (chroma about 42 against 56 for accepted), rejected
    purple was dark navy (L about 24), rejected brown was warm beige (L about 56 against 45),
    rejected grey was tinted (chroma about 9.5 against 6.7), and rejected black was dim rather than
    black (L about 12.5 against 9). A cell that is none of the eleven clearly is left unnamed: it
    counts toward no colour, and the share of a colour stays a share of all pixels."""

    neutral_c: float = 8.0
    """Below this chroma a cell is black, grey or white."""
    black_l: float = 18.0
    white_l: float = 82.0
    dark_l: float = 12.0
    dark_c: float = 25.0
    """A cell darker than ``dark_l`` with chroma under ``dark_c`` is black."""
    pink_from: float = 335.0
    red_from: float = 15.0
    orange_from: float = 44.0
    yellow_from: float = 75.0
    green_from: float = 96.0
    blue_from: float = 195.0
    purple_from: float = 300.0
    red_c: float = 40.0
    pink_c: float = 20.0
    pink_min_l: float = 45.0
    orange_c: float = 50.0
    orange_min_l: float = 55.0
    yellow_c: float = 45.0
    yellow_min_l: float = 65.0
    brown_c: float = 20.0
    brown_l: float = 52.0
    """Red-to-yellow cells darker than this with chroma of at least ``brown_c`` are brown."""
    green_c: float = 15.0
    blue_c: float = 15.0
    purple_c: float = 25.0
    purple_min_l: float = 25.0
    olive_h: float = 90.0


def lch2(p: Lch2Params = Lch2Params()) -> np.ndarray:
    lum, c, h = cell_lch()
    out = np.full(CELLS, NONE, dtype=np.uint8)

    def put(mask: np.ndarray, name: str) -> None:
        out[mask] = IDX[name]

    pink = (h >= p.pink_from) | (h < p.red_from)
    red = (h >= p.red_from) & (h < p.orange_from)
    orange = (h >= p.orange_from) & (h < p.yellow_from)
    yellow = (h >= p.yellow_from) & (h < p.green_from)
    green = (h >= p.green_from) & (h < p.blue_from)
    blue = (h >= p.blue_from) & (h < p.purple_from)
    purple = (h >= p.purple_from) & (h < p.pink_from)
    warm = red | orange | yellow
    put(warm & (lum < p.brown_l) & (c >= p.brown_c), 'brown')
    put(pink & (c >= p.pink_c) & (lum >= p.pink_min_l), 'pink')
    put(pink & (c >= p.red_c) & (lum < p.pink_min_l), 'red')
    put(red & (c >= p.red_c) & (lum >= p.brown_l * 0.6), 'red')
    put(red & (c >= p.red_c + 15), 'red')
    put(orange & (c >= p.orange_c) & (lum >= p.orange_min_l), 'orange')
    put(yellow & (c >= p.yellow_c) & (lum >= p.yellow_min_l), 'yellow')
    put(yellow & (lum < p.yellow_min_l) & (c >= p.brown_c) & (h >= p.olive_h), 'green')
    put(green & (c >= p.green_c), 'green')
    put(blue & (c >= p.blue_c), 'blue')
    put(purple & (c >= p.purple_c) & (lum >= p.purple_min_l), 'purple')
    put(purple & (c >= p.purple_c) & (lum < p.purple_min_l) & (h < 315), 'blue')
    put(purple & (c >= p.purple_c) & (lum < p.purple_min_l) & (h >= 315), 'purple')
    neutral = c < p.neutral_c
    put(neutral, 'grey')
    put(neutral & (lum < p.black_l), 'black')
    put(neutral & (lum > p.white_l), 'white')
    put((lum < p.dark_l) & (c < p.dark_c), 'black')
    return out


@dataclass(frozen=True)
class Lch3Weighted(colours.Lch3Params):
    """The product's ``lch3`` parameters plus the research weights of ``lch3_weights`` (tried in round 2
    and not kept, plan section 2.1): all off by default.

    A cell keeps one class (the table stays one byte per cell) and gets a weight in ``[0, 1]``: the
    product of how close its hue is to its colour's focal hue (1 within ``focal_core`` degrees, falling
    linearly to 0 over ``focal_fall`` more; the focal hues are the median hue of the photos the first
    candidate's judges accepted), optionally how far it is inside its sector (``margin``), and how far
    its chroma is above its class's floor (1 from ``ramp`` above the floor, 0 at it). A colour's
    strength is the weighted share. Black, white and grey weigh 1."""

    margin: float = 0.0
    """Degrees inside a border where the hue weight reaches 1 (0: no border slope)."""
    ramp: float = 0.0
    """Chroma above a class's floor where the chroma weight reaches 1 (0: crisp)."""
    focal_core: float = 0.0
    """Degrees around a colour's focal hue where the focal weight is 1 (with ``focal_fall``)."""
    focal_fall: float = 0.0
    """Degrees past the core over which the focal weight falls to 0 (0: no focal weight)."""
    focal_red: float = 35.0
    focal_orange: float = 52.0
    focal_yellow: float = 88.0
    focal_brown: float = 53.0
    focal_pink: float = 350.0
    focal_purple: float = 318.0


def _sectors(p: Lch3Weighted) -> dict[str, tuple[float, float]]:
    return {
        'pink': (p.pink_from, p.red_from),
        'red': (p.red_from, p.orange_from),
        'orange': (p.orange_from, p.yellow_from),
        'yellow': (p.yellow_from, p.green_from),
        'green': (p.green_from, p.blue_from),
        'blue': (p.blue_from, p.purple_from),
        'purple': (p.purple_from, p.pink_from),
        'brown': (p.brown_from, p.brown_to),
    }


def _inside(h: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Degrees of ``h`` inside the sector ``[lo, hi)`` (it may wrap past 360), negative outside."""
    width = (hi - lo) % 360.0
    off = (h - lo) % 360.0
    return np.where(off < width, np.minimum(off, width - off), -1.0)


def lch3_weights(p: Lch3Weighted) -> np.ndarray:
    """The weight of every cell for its own class (see :class:`Lch3Weighted`)."""
    _lum, c, h = cell_lch()
    cls = lch3_classes(p)
    w = np.ones(CELLS)
    floors = {
        'pink': p.pink_c,
        'red': p.red_c,
        'orange': p.orange_c,
        'yellow': p.yellow_c,
        'green': p.green_c,
        'blue': p.blue_c,
        'purple': p.purple_c,
        'brown': p.brown_c,
    }
    sectors = _sectors(p)
    for name, floor in floors.items():
        mine = cls == IDX[name]
        hue_w = np.ones(CELLS)
        if p.margin and name != 'brown':
            hue_w = np.clip(_inside(h, *sectors[name]) / p.margin, 0.0, 1.0)
        focal = getattr(p, f'focal_{name}', None)
        if p.focal_fall and focal is not None:
            off = np.abs((h - focal + 180.0) % 360.0 - 180.0)
            hue_w = hue_w * np.clip(1.0 - (off - p.focal_core) / p.focal_fall, 0.0, 1.0)
        chroma_w = np.clip((c - floor) / p.ramp, 0.0, 1.0) if p.ramp else np.ones(CELLS)
        w = np.where(mine, hue_w * chroma_w, w)
    w[cls == NONE] = 0.0
    return w


def lch3(p: Lch3Weighted = Lch3Weighted()) -> np.ndarray:
    classes: np.ndarray = lch3_classes(p)
    return classes


MODELS: dict[str, Callable[[], np.ndarray]] = {
    'current': current,
    'lch': lch,
    'lch2': lch2,
    'lch3': lch3,
    'lch3_plain': lch3,
}
#: The per-cell weight of a model that has one (a model without weighs every cell 1; ``lch3_plain`` is
#: ``lch3``'s classes counted plainly, what membership reads).
WEIGHTS: dict[str, Callable[[], np.ndarray]] = {'lch3': lambda: lch3_weights(Lch3Weighted())}
