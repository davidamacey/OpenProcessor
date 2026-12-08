"""The eleven colours a photo is searched by, and the rule that picks up to three per photo.

The engine's ``signals`` branch counts the pixels of its sRGB picture into twelve classes: the eleven
colours of :data:`PALETTE` and :data:`UNNAMED` (``colour_counts``, INT64 ``[2, 12]``: row 0 the whole
picture, row 1 its centre box). This module owns the order, the served words, the naming model's
parameters and the rule that turns the counts into the colours stored in ``photo_colours``.

The naming model is ``lch3`` (plan ``docs/design/colour_naming_v2_plan.md``, section 2.1): a crisp
parametric model in CIE LCh with an achromatic centre, then hue sectors whose split depends on the
lightness plane, and an unnamed class for muted, skin-like and beige cells. It is set up like the
model of Benavente, Vanrell and Baldrich, "Parametric fuzzy sets for automatic color naming" (JOSA A
25(10), 2008); the parameters are our own, set from what blind judges accepted and rejected on public
photos. It is tabulated per cell of :data:`TABLE_BITS` bits per channel
(``scripts/codegen/frame_engine_colour_goldens.py`` makes the table with numpy; the engine's
``branches/colour_names.rs`` makes the same table and ``engine/crates/frame_engine/tests/golden/colours.json``
holds the two to each other), so a pixel is one table read. No pixel work happens here.

Sources (read for this module):

* The eleven terms are the basic colour terms of Berlin and Kay, *Basic Color Terms* (1969): black,
  white, red, green, yellow, blue, brown, purple, pink, orange, grey. Cyan-like colours (teal,
  turquoise, sky blue) are named blue, as most English speakers do.
* The learned table of van de Weijer et al., "Learning Color Names for Real-World Applications"
  (IEEE TIP 2009) is not used: its licence is not stated.
* CIELAB and LCh from sRGB are the W3C CSS Color 4 formulas
  (https://www.w3.org/TR/css-color-4/#color-conversion-code): the sRGB transfer function, the D65
  matrix, the Bradford adaptation to D50, ``epsilon = 216/24389``, ``kappa = 24389/27``.
* Dominant-colour practice: low-chroma pixels are not given a hue, and the centre of the picture counts
  more (US patent 12020459; the weighted dominant colour descriptor of content-based image retrieval).

The order of :data:`PALETTE` is stored in the database as indexes and never changes; a new colour is
appended.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass


#: The share of the picture a colour needs to be kept (its strength).
SHARE_MIN = 0.08
#: The share black, white and grey need: a photo with a dark frame is not a black photo.
NEUTRAL_SHARE_MIN = 0.35
#: The most colours kept for one photo.
MAX_COLOURS = 3
#: Levels per channel of the table the engine classifies through (64: two bits dropped).
TABLE_BITS = 6
#: The side of the centre box as a share of the picture's side (the middle 60%).
CENTRE = 0.6
#: The part of a colour's strength that is its share of the centre box; the rest is its share of the picture.
CENTRE_WEIGHT = 0.5


@dataclass(frozen=True)
class Colour:
    """One colour of the filter: its stored index is its place in :data:`PALETTE`."""

    name: str
    """The value of the ``colour`` filter term."""
    label: str
    swatch: str
    """A CSS colour for the chip; a display value."""
    neutral: bool


PALETTE: tuple[Colour, ...] = (
    Colour('black', 'Black', '#212121', True),
    Colour('white', 'White', '#f5f5f5', True),
    Colour('grey', 'Gray', '#9e9e9e', True),
    Colour('red', 'Red', '#d32f2f', False),
    Colour('orange', 'Orange', '#f57c00', False),
    Colour('yellow', 'Yellow', '#fbc02d', False),
    Colour('green', 'Green', '#388e3c', False),
    Colour('blue', 'Blue', '#1976d2', False),
    Colour('purple', 'Purple', '#7b1fa2', False),
    Colour('pink', 'Pink', '#ec407a', False),
    Colour('brown', 'Brown', '#795548', False),
)
COUNT = len(PALETTE)
NAMES: tuple[str, ...] = tuple(c.name for c in PALETTE)
#: The class of a cell that is none of the eleven (muted, skin-like, beige, cream, salmon, peach): it
#: counts toward no colour but stays in the picture's total.
UNNAMED = COUNT
#: Classes counted per row of ``colour_counts``.
CLASSES = COUNT + 1


@dataclass(frozen=True)
class Lch3Params:
    """The boundaries of the ``lch3`` model: hues in degrees, L and C of CIELAB D50.

    Cells are named in this order and a later rule overwrites an earlier one (the table of the plan,
    section 2.1; ``frame_engine_colour_goldens.lch3_classes`` is the executable form):
    brown, pink, red, orange, yellow, olive green, green, blue, purple, then the achromatic centre
    (grey, black, white) and the dark low-chroma cells (black)."""

    neutral_c: float = 8.0
    """Below this chroma a cell is black, grey or white."""
    black_l: float = 18.0
    white_l: float = 75.0
    """Snow is white (owner decision, round 2)."""
    dark_l: float = 12.0
    dark_c: float = 25.0
    """A cell darker than ``dark_l`` with chroma under ``dark_c`` is black."""
    pink_from: float = 338.0
    red_from: float = 3.0
    orange_from: float = 41.0
    yellow_from: float = 62.0
    green_from: float = 100.0
    blue_from: float = 195.0
    purple_from: float = 300.0
    red_c: float = 40.0
    red_max_l: float = 65.0
    vivid_c: float = 60.0
    """A light red (above ``red_max_l``) is red only with this chroma; below it, salmon or peach: unnamed."""
    pink_c: float = 25.0
    pink_min_l: float = 45.0
    orange_c: float = 50.0
    orange_min_l: float = 55.0
    orange_vivid_min_l: float = 38.4
    """A vivid orange (chroma ``vivid_c``) darker than ``orange_min_l`` stays orange down to this L."""
    yellow_c: float = 45.0
    yellow_min_l: float = 65.0
    brown_c: float = 28.0
    brown_max_c: float = 60.0
    brown_l: float = 48.0
    brown_from: float = 25.0
    brown_to: float = 72.0
    green_c: float = 15.0
    blue_c: float = 15.0
    purple_c: float = 35.0
    purple_min_l: float = 32.0
    olive_h: float = 90.0
    """Dark yellow from this hue is olive: green."""
    violet_split: float = 306.0
    """A dark violet (purple sector, L below ``purple_min_l``) is blue below this hue, purple from it.

    The sRGB blue axis sits at hue 301 and every dark step of it (blue, mediumblue, darkblue, navy) is darker than
    L 30, so a saturated blue is a dark cell just inside the purple sector; the lightest of them has L 29.6, the
    lightest purple of the same hue (mediumpurple) L 55. The first dark purple hue is 308.9 (rebeccapurple, indigo
    310.5). Measured in ``scripts/research/colour_names/border_evidence.py``; results in the plan, section 2.8."""


#: The parameters the product ships.
LCH3 = Lch3Params()


@dataclass(frozen=True)
class ColourHit:
    """A colour kept for a photo: its :data:`PALETTE` index and its strength in ``(0, 1]``."""

    index: int
    strength: float


def _shares(row: Sequence[int], name: str) -> list[float]:
    if len(row) != CLASSES:
        msg = f'colour_counts {name} row holds {len(row)} values, not {CLASSES}'
        raise ValueError(msg)
    if any(c < 0 for c in row):
        msg = f'colour_counts {name} row holds a negative count'
        raise ValueError(msg)
    total = sum(row)
    if total <= 0:
        msg = f'colour_counts {name} row counts no pixels'
        raise ValueError(msg)
    return [c / total for c in row]


def pick_colours(whole: Sequence[int], centre: Sequence[int]) -> list[ColourHit]:
    """The colours kept for a photo whose pixels fell ``whole`` (the picture) and ``centre`` (its
    centre box) into the :data:`CLASSES` classes: at most :data:`MAX_COLOURS`, the strongest first
    (the lower index on a tie).

    A colour's strength is :data:`CENTRE_WEIGHT` of its share of the centre box plus the rest of its
    share of the whole picture; both shares are over all the pixels of their area, unnamed ones
    included. A colour is kept with a strength of at least :data:`SHARE_MIN`, and a neutral one (black,
    white, grey) of at least :data:`NEUTRAL_SHARE_MIN`. A centre row of no pixels (a picture under 3
    pixels on a side) is the whole row. An empty list is a photo with no prominent colour.

    Raises:
        ValueError: a row is not :data:`CLASSES` numbers, holds a negative count or counts no pixel
            (the engine answered no picture; a failed branch is never stored as a value).
    """
    whole_shares = _shares(whole, 'whole')
    no_centre = len(centre) == CLASSES and sum(centre) == 0
    centre_shares = whole_shares if no_centre else _shares(centre, 'centre')
    hits = [
        ColourHit(
            index, CENTRE_WEIGHT * centre_shares[index] + (1 - CENTRE_WEIGHT) * whole_shares[index]
        )
        for index in range(COUNT)
    ]
    kept = [
        hit
        for hit in hits
        if hit.strength >= (NEUTRAL_SHARE_MIN if PALETTE[hit.index].neutral else SHARE_MIN)
    ]
    kept.sort(key=lambda hit: (-hit.strength, hit.index))
    return kept[:MAX_COLOURS]


def identity() -> dict[str, object]:
    """What decides the colours a photo gets, for the signals analyser's parameters: a changed
    palette, model or rule is a new analyser row."""
    return {
        'names': list(NAMES),
        'model': 'lch3',
        'params': asdict(LCH3),
        'table_bits': TABLE_BITS,
        'centre': CENTRE,
        'centre_weight': CENTRE_WEIGHT,
        'share_min': SHARE_MIN,
        'neutral_share_min': NEUTRAL_SHARE_MIN,
        'max_colours': MAX_COLOURS,
    }


def index_of(name: str) -> int:
    """The stored index of the colour ``name``.

    Raises:
        ValueError: ``name`` is not a served colour.
    """
    try:
        return NAMES.index(name)
    except ValueError:
        msg = f'colour: {name!r} is not one of {", ".join(NAMES)}'  # uk-ok: names the filter term
        raise ValueError(msg) from None
