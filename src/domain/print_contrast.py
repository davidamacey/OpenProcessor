"""Caption contrast over a photo (chapter 12): when a caption reads on what lies under it, and what to do when
it does not.

The measure is the WCAG 2.x contrast ratio of two relative luminances, ``(L1 + 0.05) / (L2 + 0.05)``, and the
bar is the 4.5 to 1 of its normal-size text level (https://www.w3.org/TR/WCAG22/#contrast-minimum). A page has
no transparency (no alpha anywhere), so the treatment is a text colour, else an opaque backing under the text.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final


MIN_CONTRAST: Final = 4.5
LIGHT: Final = '#ffffff'
DARK: Final = '#111111'
_RED, _GREEN, _BLUE = 0.2126, 0.7152, 0.0722
_FLARE: Final = 0.05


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


def treat_caption(colour: str, backdrop: float) -> Treatment:
    """How to set a caption of ``colour`` over a backdrop of relative luminance ``backdrop``: as it is when it
    reads; else in the light or the dark colour that reads best; else, when the backdrop is a mid tone that
    neither reads on, in the better one of the two on an opaque backing of the other."""
    if contrast(luminance_of(colour), backdrop) >= MIN_CONTRAST:
        return Treatment(colour, None)
    best = max((LIGHT, DARK), key=lambda c: contrast(luminance_of(c), backdrop))
    if contrast(luminance_of(best), backdrop) >= MIN_CONTRAST:
        return Treatment(best, None)
    return Treatment(best, DARK if best == LIGHT else LIGHT)
