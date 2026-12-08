"""Caption contrast over a photo (chapter 12): when a caption reads on what lies under it, and what to do when
it does not.

The measure is the WCAG 2.x contrast ratio of two relative luminances, ``(L1 + 0.05) / (L2 + 0.05)``, and the
bar is the 4.5 to 1 of its normal-size text level (https://www.w3.org/TR/WCAG22/#contrast-minimum). A photo
under a caption is not one tone: the ratio is taken against every cell of the ground and the caption must read
on all but the worst :data:`WORST_SHARE` of them, so a busy ground (glass, foliage, a pattern) that a mean would
smooth into a safe grey is seen, and a ground that is dark only on average (white words over a sky that
brightens in a corner) gets the opaque backing, the scrim, instead of passing on its median. A page has no transparency (no alpha anywhere), so the treatment is a text
colour, else an opaque backing under the text.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    from collections.abc import Sequence


MIN_CONTRAST: Final = 4.5
LIGHT: Final = '#ffffff'
DARK: Final = '#111111'
_RED, _GREEN, _BLUE = 0.2126, 0.7152, 0.0722
_FLARE: Final = 0.05
WORST_SHARE: Final = 0.05
"""The share of the ground's cells a caption may fail to read on: a stray speck, not a bright corner (a tenth
let white words stand on a photo whose brightest tenth read at 3.5 to 4.5, with no scrim)."""


@dataclass(frozen=True)
class Treatment:
    """The colour a caption is set in and the opaque colour under its box (``None``: none)."""

    colour: str
    backing: str | None


def linear(channel: int) -> float:
    """One 8-bit sRGB channel as a linear light value."""
    c = channel / 255
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def relative_luminance(red: int, green: int, blue: int) -> float:
    """The WCAG relative luminance of an sRGB colour, 0 (black) to 1 (white)."""
    return _RED * linear(red) + _GREEN * linear(green) + _BLUE * linear(blue)


def luminance_of(colour: str) -> float:
    """The relative luminance of a ``#rrggbb`` colour."""
    return relative_luminance(int(colour[1:3], 16), int(colour[3:5], 16), int(colour[5:7], 16))


def contrast(a: float, b: float) -> float:
    """The contrast ratio of two relative luminances, 1 to 21, whichever is lighter."""
    lighter, darker = max(a, b), min(a, b)
    return (lighter + _FLARE) / (darker + _FLARE)


def worst_contrast(text: float, cells: Sequence[float]) -> float:
    """The contrast of a text of relative luminance ``text`` against the ground ``cells`` (each a relative
    luminance), ignoring the :data:`WORST_SHARE` of them it reads worst on."""
    ratios = sorted(contrast(text, c) for c in cells)
    return ratios[int(WORST_SHARE * (len(ratios) - 1))]


def treat_caption(colour: str, cells: Sequence[float]) -> Treatment:
    """How to set a caption of ``colour`` over a ground whose cells have the relative luminances ``cells``:
    as it is when it reads; else in the light or the dark colour that reads best; else, when the ground is
    mixed so that neither reads on it, in the better one of the two on an opaque backing of the other."""
    if worst_contrast(luminance_of(colour), cells) >= MIN_CONTRAST:
        return Treatment(colour, None)
    best = max((LIGHT, DARK), key=lambda c: worst_contrast(luminance_of(c), cells))
    if worst_contrast(luminance_of(best), cells) >= MIN_CONTRAST:
        return Treatment(best, None)
    return Treatment(best, DARK if best == LIGHT else LIGHT)
