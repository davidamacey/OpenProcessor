"""The eleven colours a photo is searched by, and the rule that picks up to three per photo.

The engine's ``signals`` branch counts the pixels of its sRGB picture into these colours
(``colour_counts``, INT64 ``[1, 11]``, in :data:`PALETTE` order); this module owns the order, the
served words, and the rule that turns the counts into the indexes stored in ``photo_signals.colours``.
No model is involved: a pixel takes the colour of the nearest prototype in CIELAB.

Sources (read for this module):

* The eleven terms are the basic colour terms of Berlin and Kay, *Basic Color Terms* (1969): black,
  white, red, green, yellow, blue, brown, purple, pink, orange, grey. Cyan-like colours (teal,
  turquoise, sky blue) are named blue, as most English speakers do.
* The prototypes are our own: CSS named colours
  (https://www.w3.org/TR/css-color-4/#named-colors) that an English speaker calls by the basic term,
  several per term so that light, mid and dark shades of one term all land on it. The learned
  centroids of van de Weijer et al., "Learning Color Names for Real-World Applications" (IEEE TIP
  2009) are not used: the licence of the published table is not stated. The judge row of the
  chapter's gate decides whether this palette is good enough, and a prototype is the only thing that
  changes when it is not.
* CIELAB from sRGB is the CIE 15 formula as the W3C CSS Color 4 sample code writes it
  (https://www.w3.org/TR/css-color-4/#color-conversion-code): the sRGB transfer function, the D65
  matrix, the Bradford adaptation to D50, ``epsilon = 216/24389``, ``kappa = 24389/27``.
  The engine tabulates the nearest prototype at 64 levels per channel (``branches/colour_names.rs``
  holds the same prototypes; ``native/frame_engine/tests/golden/colours.json``, made by
  ``scripts/codegen/frame_engine_colour_goldens.py`` with a numpy twin of the table, holds the two
  to each other).

The order of :data:`PALETTE` is stored in the database as indexes and never changes; a new colour is
appended.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


#: The share of a photo's pixels a colour needs to be kept.
SHARE_MIN = 0.08
#: The share black, white and grey need: a photo with a dark frame is not a black photo.
NEUTRAL_SHARE_MIN = 0.4
#: The most colours kept for one photo.
MAX_COLOURS = 3
#: Levels per channel of the table the engine classifies through (64: two bits dropped).
TABLE_BITS = 6

Rgb = tuple[int, int, int]


@dataclass(frozen=True)
class Colour:
    """One colour of the filter: its stored index is its place in :data:`PALETTE`."""

    name: str
    """The value of the ``colour`` filter term."""
    label: str
    swatch: str
    """A CSS colour for the chip; a display value, not a prototype."""
    neutral: bool
    prototypes: tuple[Rgb, ...]
    """sRGB prototypes (8-bit); a pixel is this colour when one of them is its nearest."""


def _hex(*values: str) -> tuple[Rgb, ...]:
    return tuple((int(v[0:2], 16), int(v[2:4], 16), int(v[4:6], 16)) for v in values)


PALETTE: tuple[Colour, ...] = (
    Colour('black', 'Black', '#212121', True, _hex('000000', '1c1c1c')),
    Colour('white', 'White', '#f5f5f5', True, _hex('ffffff', 'f5f5f5')),  # white, whitesmoke
    Colour(
        'grey', 'Grey', '#9e9e9e', True, _hex('808080', 'a9a9a9', '696969', 'c0c0c0', 'dcdcdc')
    ),  # gray, darkgray, dimgray, silver, gainsboro
    Colour(
        'red', 'Red', '#d32f2f', False, _hex('ff0000', 'dc143c', 'b22222', '8b0000', '800000')
    ),  # red, crimson, firebrick, darkred, maroon
    Colour('orange', 'Orange', '#f57c00', False, _hex('ffa500', 'ff8c00', 'ff4500')),
    # orange, darkorange, orangered
    Colour('yellow', 'Yellow', '#fbc02d', False, _hex('ffff00', 'ffd700', 'f0e68c')),
    # yellow, gold, khaki
    Colour(
        'green',
        'Green',
        '#388e3c',
        False,
        _hex('008000', '32cd32', '228b22', '006400', '6b8e23', '2e8b57', '9acd32', '90ee90'),
    ),  # green, limegreen, forestgreen, darkgreen, olivedrab, seagreen, yellowgreen, lightgreen
    Colour(
        'blue',
        'Blue',
        '#1976d2',
        False,
        _hex(
            '0000ff', '4169e1', '1e90ff', '87ceeb', '000080', '4682b4', 'add8e6', '008080', '00bfff'
        ),
    ),  # blue, royalblue, dodgerblue, skyblue, navy, steelblue, lightblue, teal, deepskyblue
    Colour(
        'purple', 'Purple', '#7b1fa2', False, _hex('800080', '9400d3', '9370db', '4b0082', 'da70d6')
    ),
    # purple, darkviolet, mediumpurple, indigo, orchid
    Colour('pink', 'Pink', '#ec407a', False, _hex('ffc0cb', 'ff69b4', 'ff1493', 'ffb6c1')),
    # pink, hotpink, deeppink, lightpink
    Colour(
        'brown',
        'Brown',
        '#795548',
        False,
        _hex('a52a2a', '8b4513', 'a0522d', 'd2691e', 'cd853f', 'd2b48c'),
    ),  # brown, saddlebrown, sienna, chocolate, peru, tan
)
COUNT = len(PALETTE)
NAMES: tuple[str, ...] = tuple(c.name for c in PALETTE)


def pick_colours(counts: Sequence[int]) -> list[int]:
    """The indexes kept for a photo whose pixels fell ``counts`` into the palette: at most
    :data:`MAX_COLOURS`, the largest share first (the lower index on a tie), each with a share of
    at least :data:`SHARE_MIN`, and a neutral colour (black, white, grey) only with at least
    :data:`NEUTRAL_SHARE_MIN`. An empty list is a photo counted with no prominent colour.

    Raises:
        ValueError: ``counts`` is not one number per colour, a count is negative, or no pixel is
            counted (the engine answered no picture; a failed branch is never stored as a value).
    """
    if len(counts) != COUNT:
        msg = f'colour_counts holds {len(counts)} values, not {COUNT}'
        raise ValueError(msg)
    if any(c < 0 for c in counts):
        raise ValueError('colour_counts holds a negative count')
    total = sum(counts)
    if total <= 0:
        raise ValueError('colour_counts counts no pixels')
    kept = [
        (-count, index)
        for index, count in enumerate(counts)
        if count / total >= (NEUTRAL_SHARE_MIN if PALETTE[index].neutral else SHARE_MIN)
    ]
    return [index for _, index in sorted(kept)[:MAX_COLOURS]]


def identity() -> dict[str, object]:
    """What decides the colours a photo gets, for the signals analyser's parameters: a changed
    palette, table or rule is a new analyser row."""
    return {
        'names': list(NAMES),
        'prototypes': [[f'{r:02x}{g:02x}{b:02x}' for r, g, b in c.prototypes] for c in PALETTE],
        'table_bits': TABLE_BITS,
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
        msg = f'colour: {name!r} is not one of {", ".join(NAMES)}'
        raise ValueError(msg) from None
