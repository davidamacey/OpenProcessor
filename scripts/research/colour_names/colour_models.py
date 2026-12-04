"""Colour-naming models as functions of the 64-level table cell (what the engine can tabulate).

Every model answers, for each of the ``2 ** 18`` cells of ``src/domain/colours.py``'s table (judged at
the whole level ``4 * cell + 2``, as the engine's table is), one of the eleven palette indexes. The
engine classifies a pixel by one table read, so any of these models costs the engine nothing more
than the current one: only the table it builds changes.

* ``current``: the nearest of the CSS-named prototypes in CIELAB, the product's table today
  (``scripts/codegen/frame_engine_colour_goldens.class_table``).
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

from frame_engine_colour_goldens import class_table, lab_of  # the product's own table and Lab

from src.domain import colours


NAMES = colours.NAMES
IDX = {n: i for i, n in enumerate(NAMES)}
NEUTRAL = np.array([c.neutral for c in colours.PALETTE])
CELLS = 1 << (3 * colours.TABLE_BITS)


@functools.cache
def cell_lch() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(L, C, h)`` of every cell, ``h`` in degrees ``[0, 360)``."""
    n = 1 << colours.TABLE_BITS
    step = 256 // n
    centres = np.arange(n) * step + step // 2
    r, g, b = np.meshgrid(centres, centres, centres, indexing='ij')
    lab = lab_of(np.stack([r.ravel(), g.ravel(), b.ravel()], axis=1))
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360.0
    return lab[:, 0], chroma, hue


def current() -> np.ndarray:
    return np.asarray(class_table(), dtype=np.uint8)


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


MODELS: dict[str, Callable[[], np.ndarray]] = {'current': current, 'lch': lch, 'lch2': lch2}
