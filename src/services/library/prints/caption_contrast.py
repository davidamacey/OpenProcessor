"""Captions over a photo that can be read (chapter 12): the render document is corrected from the crop's pixels.

The layout is pure arithmetic and knows no pixel, so a caption's colour is the template's. Before the program
draws the pages, each text that lies on a picture is measured against the crop file under it (the mean
relative luminance of the region), and set in a colour that reads, or on an opaque backing when none does
(:func:`src.domain.print_contrast.treat_caption`). Text on no picture (the page's own paper) is left alone.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

from PIL import Image

from src.domain.print_contrast import relative_luminance, treat_caption


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

_GRID: Final = 8
"""The region is reduced to this many pixels a side before it is averaged."""


def _inside(box: Sequence[float], picture: Sequence[float]) -> bool:
    return (
        picture[0] <= box[0]
        and picture[1] <= box[1]
        and box[2] <= picture[2]
        and box[3] <= picture[3]
    )


def _backdrop(file: Path, box: Sequence[float], picture: Sequence[float]) -> float:
    """The mean relative luminance of the part of the crop file ``file`` (shown in ``picture``) under ``box``."""
    with Image.open(file) as image:
        width, height = image.size
        pw, ph = picture[2] - picture[0], picture[3] - picture[1]
        region = (
            round((box[0] - picture[0]) / pw * width),
            round((box[1] - picture[1]) / ph * height),
            max(
                round((box[2] - picture[0]) / pw * width),
                round((box[0] - picture[0]) / pw * width) + 1,
            ),
            max(
                round((box[3] - picture[1]) / ph * height),
                round((box[1] - picture[1]) / ph * height) + 1,
            ),
        )
        small = image.convert('RGB').crop(region).resize((_GRID, _GRID), Image.Resampling.BOX)
        raw = small.tobytes()
    pixels = [(raw[i], raw[i + 1], raw[i + 2]) for i in range(0, len(raw), 3)]
    return sum(relative_luminance(*p) for p in pixels) / len(pixels)


def apply(document: dict[str, Any], inputs: Path) -> int:
    """Correct the captions of ``document`` (the ``print_render/1`` dict) in place; the number set differently.

    ``inputs`` holds the crop files the pictures name."""
    changed = 0
    for page in document['pages']:
        items: list[dict[str, Any]] = page['items']
        pictures = [i['image'] for i in items if 'image' in i]
        out: list[dict[str, Any]] = []
        for item in items:
            text = item.get('text')
            picture = (
                None
                if text is None
                else next((p for p in pictures if _inside(text['box_mm'], p['box_mm'])), None)
            )
            if text is None or picture is None:
                out.append(item)
                continue
            level = _backdrop(inputs / picture['file'], text['box_mm'], picture['box_mm'])
            treatment = treat_caption(text['colour'], level)
            if treatment.colour != text['colour'] or treatment.backing is not None:
                changed += 1
                text['colour'] = treatment.colour
            if treatment.backing is not None:
                out.append(
                    {
                        'shape': {
                            'box_mm': list(text['box_mm']),
                            'fill': treatment.backing,
                            'stroke': None,
                            'stroke_pt': 0.0,
                        }
                    }
                )
            out.append(item)
        page['items'] = out
    return changed
