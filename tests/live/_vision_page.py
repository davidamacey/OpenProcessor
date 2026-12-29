"""A made A4 page of small print at 300 dots per inch whose every line is known, and the comparison of
what was read with it: each line once. ``tests/test_vision_live_helpers.py`` tests both offline;
``tests/live/test_vision_large_page.py`` reads the page on a card.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from typing import TYPE_CHECKING

from PIL import Image, ImageDraw, ImageFont


if TYPE_CHECKING:
    from collections.abc import Sequence

    from openprocessor_vision import pb


#: A4 (210 by 297 mm) at 300 dots per inch.
PAGE = (2480, 3508)
#: 9 point type at 300 dots per inch is 37.5 pixels.
FONT_PX = 38
MARGIN = 150
PITCH = 72
#: A read line is the expected one at this likeness of their letters (case and spaces apart): print
#: this clean is read almost exactly, and another line of the page is far below it.
ALIKE = 0.8

_FIRST = ('amber', 'bright', 'copper', 'dusty', 'eastern', 'frozen', 'gentle', 'hollow')
_SECOND = ('harbour', 'ledger', 'orchard', 'quarry', 'station', 'meadow', 'foundry', 'library')
_VERB = ('keeps', 'sends', 'holds', 'counts', 'orders', 'weighs', 'stores', 'lists')


@dataclass(frozen=True)
class Line:
    text: str
    #: The middle of the line as a share of the page height.
    middle: float
    #: The height of the line's pitch as a share of the page height.
    pitch: float


def lines_of_the_page() -> list[tuple[int, str]]:
    """``(top, text)`` of every line, no two texts alike."""
    tops = range(MARGIN, PAGE[1] - MARGIN - FONT_PX, PITCH)
    return [
        (
            top,
            (
                f'Row {n:02d}: the {_FIRST[n % 8]} {_SECOND[(n * 3 + n // 8) % 8]} '
                f'{_VERB[(n * 5) % 8]} {1009 + n * 137} parcels'
            ),
        )
        for n, top in enumerate(tops)
    ]


def sheet() -> tuple[Image.Image, list[Line]]:
    """The page and its lines."""
    image = Image.new('RGB', PAGE, 'white')
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=FONT_PX)
    lines = []
    for top, text in lines_of_the_page():
        draw.text((MARGIN, top), text, fill='black', font=font)
        _, y1, _, y2 = draw.textbbox((MARGIN, top), text, font=font)
        lines.append(Line(text, (y1 + y2) / 2 / PAGE[1], PITCH / PAGE[1]))
    return image, lines


def _letters(text: str) -> str:
    return ''.join(text.split()).casefold()


def _middle(line: pb.TextLine) -> float:
    q = line.quad
    return (q.top_left.y + q.top_right.y + q.bottom_right.y + q.bottom_left.y) / 4


@dataclass(frozen=True)
class Reading:
    """What is wrong with a reading of the page; all three empty when each line came once."""

    lost: list[str]
    doubled: list[str]
    extra: list[str]


def compare(expected: Sequence[Line], got: Sequence[pb.TextLine]) -> Reading:
    """A read line belongs to the page's line at its height whose letters are alike."""
    found = [0] * len(expected)
    extra = []
    for read in got:
        middle = _middle(read)
        for at, line in enumerate(expected):
            if abs(middle - line.middle) > line.pitch / 2:
                continue
            alike = difflib.SequenceMatcher(None, _letters(read.text), _letters(line.text)).ratio()
            if alike >= ALIKE:
                found[at] += 1
                break
        else:
            extra.append(read.text)
    return Reading(
        lost=[line.text for line, n in zip(expected, found, strict=True) if n == 0],
        doubled=[line.text for line, n in zip(expected, found, strict=True) if n > 1],
        extra=extra,
    )
