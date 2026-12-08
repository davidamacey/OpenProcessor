"""Captions over a photo that can be read (chapter 12): the render document is corrected from the crop's pixels.

The layout is pure arithmetic and knows no pixel, so a caption's colour is the template's. Before the program
draws the pages, each text that lies on a picture is measured against the crop file under the words
themselves (their extent is estimated from the text, its size and its alignment: a caption box is a wide
strip and the words fill a small part of it), cell by cell, and set in a colour that reads on all but the
worst twentieth of the cells, or on an opaque backing of just that extent when none does
(:func:`src.domain.print_contrast.treat_caption`). Text on no picture (the page's own paper) is left alone.

Python opens no photo (``tests/library/test_no_python_pixels.py``): the cells of every caption are asked of the
print program in one call (``op-print ground``, :func:`src.clients.print_engine.ground_cells`), which answers each
cell's relative luminance. What this module decides is where the words stand and what colour reads on the answer.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any, Final

from src.clients.print_engine import GroundAsk
from src.domain.print_contrast import treat_caption


Ground = Callable[[Sequence[GroundAsk]], list[list[float]]]
"""Answers each ask with the relative luminance of its cells, row by row (``print_engine.ground_cells``)."""

PT_MM: Final = 25.4 / 72
ADVANCE_EM: Final = 0.6
"""A generous average advance of a Latin glyph, in ems: the estimated line is never shorter than the real one."""
LINE_EM: Final = 1.25
"""The distance between baselines in ems (``LINE_PITCH_EM`` of ``engine/crates/op_print``)."""
PAD_MM: Final = 1.5
"""The ground read and the backing drawn extend this far past the estimated words."""
CELL_MM: Final = 0.7
"""One cell of the ground is about a stroke of a caption's letters."""
MAX_CELLS: Final = (160, 40)


def _inside(box: Sequence[float], picture: Sequence[float]) -> bool:
    return (
        picture[0] <= box[0]
        and picture[1] <= box[1]
        and box[2] <= picture[2]
        and box[3] <= picture[3]
    )


def words_box(text: dict[str, Any], picture: Sequence[float]) -> list[float]:
    """Where the words of ``text`` stand, in mm, padded and kept inside ``picture``: a top-anchored block
    as wide as the longest line of the estimated advances (the whole box when they wrap) and as high as its
    lines."""
    x0, y0, x1, y1 = text['box_mm']
    size = float(text['size_pt']) * PT_MM
    run = len(text['text']) * ADVANCE_EM * size
    width = min(x1 - x0, run)
    lines = max(1, math.ceil(run / (x1 - x0)))
    height = min(y1 - y0, lines * LINE_EM * size)
    left = {'left': x0, 'centre': (x0 + x1 - width) / 2, 'right': x1 - width}[text['align']]
    return [
        max(picture[0], left - PAD_MM),
        max(picture[1], y0 - PAD_MM),
        min(picture[2], left + width + PAD_MM),
        min(picture[3], y0 + height + PAD_MM),
    ]


def _ask(file: str, box: Sequence[float], picture: Sequence[float]) -> GroundAsk:
    """The part of the crop file ``file`` (shown in ``picture``) that lies under ``box``, as fractions of the
    file, with a grid of about one cell per stroke."""
    pw, ph = picture[2] - picture[0], picture[3] - picture[1]
    return GroundAsk(
        file=file,
        left=(box[0] - picture[0]) / pw,
        top=(box[1] - picture[1]) / ph,
        right=(box[2] - picture[0]) / pw,
        bottom=(box[3] - picture[1]) / ph,
        cols=min(MAX_CELLS[0], max(1, math.ceil((box[2] - box[0]) / CELL_MM))),
        rows=min(MAX_CELLS[1], max(1, math.ceil((box[3] - box[1]) / CELL_MM))),
    )


def _plan(page: dict[str, Any]) -> list[tuple[list[float], GroundAsk] | None]:
    """For each item of ``page``: the words' box and the ask of the ground under it when it is a text on a
    picture, else ``None``."""
    items: list[dict[str, Any]] = page['items']
    pictures = [i['image'] for i in items if 'image' in i]
    plan: list[tuple[list[float], GroundAsk] | None] = []
    for item in items:
        text = item.get('text')
        picture = (
            None
            if text is None
            else next((p for p in pictures if _inside(text['box_mm'], p['box_mm'])), None)
        )
        if text is None or picture is None:
            plan.append(None)
            continue
        under = words_box(text, picture['box_mm'])
        plan.append((under, _ask(picture['file'], under, picture['box_mm'])))
    return plan


def apply(document: dict[str, Any], ground: Ground) -> int:
    """Correct the captions of ``document`` (the ``print_render/1`` dict) in place; the number set differently.

    ``ground`` measures the crop files the pictures name, one call for the whole document."""
    plans = [_plan(page) for page in document['pages']]
    asks = [step[1] for plan in plans for step in plan if step is not None]
    grids = ground(asks) if asks else []
    if len(grids) != len(asks):
        msg = f'the ground of {len(asks)} captions was asked, {len(grids)} answered'
        raise ValueError(msg)
    answers = iter(grids)
    changed = 0
    for page, plan in zip(document['pages'], plans, strict=True):
        out: list[dict[str, Any]] = []
        for item, step in zip(page['items'], plan, strict=True):
            if step is None:
                out.append(item)
                continue
            text = item['text']
            treatment = treat_caption(text['colour'], next(answers))
            if treatment.colour != text['colour'] or treatment.backing is not None:
                changed += 1
                text['colour'] = treatment.colour
            if treatment.backing is not None:
                out.append(
                    {
                        'shape': {
                            'box_mm': step[0],
                            'fill': treatment.backing,
                            'stroke': None,
                            'stroke_pt': 0.0,
                        }
                    }
                )
            out.append(item)
        page['items'] = out
    return changed
