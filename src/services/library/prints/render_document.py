"""The stored layout of a print document as the render document the print program reads (``print_render/1``).

Pure arithmetic over the layout's own fields (``INTERFACE.md`` section 5): no database, no clock, no
picture. A layout holds millimetres from the top-left of each page's trim box and the bleed lies at
negative coordinates; the render document counts from the top-left of the media box, so every box moves
by the page's bleed. The program draws items in list order, so a page lists its shapes, then its
pictures, then its texts.

A slot whose fit is ``whole`` shows the photo whole inside its box: the picture is the largest box of the
photo's own shape that fits, centred, and the page colour shows around it. Every other slot's picture
fills its box, whose shape equals the crop's within 0.5 percent (the layout's rule; the program refuses
more).

The ladder side a slot's crop is asked at (``INTERFACE.md`` fact 4) is read here too, so the job asks the
engine for exactly the file a slot needs.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from src.domain.print_geometry import (
    PPI_OK,
    inches,
    ladder_side,
    level_of,
    ppi_of,
    round_box,
    round_mm,
)


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from src.domain.print_geometry import Box

RENDER_VERSION: Final = 1
MAX_PAGES: Final = 1_000
MAX_IMAGES: Final = 4_000
"""What the program refuses above (``native/op_print/src/document.rs``), counted before any work."""
DEFAULT_PAPER: Final = '#ffffff'
"""The colour of a page no shape colours: paper."""
OUTPUT_INTENT: Final[dict[str, str | None]] = {'pdf_x4': 'fogra39', 'pdf_plain': None}
"""The output intent each standard is written with (``INTERFACE.md`` section 7)."""
_EDGE: Final = 1e-6
_FALLBACK_TITLE: Final = 'Photos'


class LayoutShapeError(ValueError):
    """The stored layout lacks a field the export needs: it is refused, never guessed."""


@dataclass(frozen=True)
class SlotNeed:
    """The picture of one slot: where it is in the layout and what the engine must cut for it."""

    page: int
    """1-based page number."""
    index: int
    """1-based position of the slot on its page."""
    slot_id: str
    photo_key: int
    box_mm: Box
    crop: tuple[float, float, float, float]
    fit: str

    @property
    def file(self) -> str:
        """The name of the crop file inside the program's input folder."""
        return slot_file(self.page, self.index)


def slot_file(page: int, index: int) -> str:
    """``p001_s1.jpg``: a safe name that depends on the position only, never on a photo's name."""
    return f'p{page:03d}_s{index}.jpg'


def _box(raw: Any, where: str) -> Box:
    try:
        x0, y0, x1, y1 = (float(v) for v in raw)
    except (TypeError, ValueError):
        raise LayoutShapeError(f'{where} is not four numbers') from None
    return (x0, y0, x1, y1)


def _pages(layout: Mapping[str, Any]) -> Sequence[Mapping[str, Any]]:
    pages = layout.get('pages')
    if not isinstance(pages, list) or not pages:
        raise LayoutShapeError('the layout has no pages')
    return pages


def slot_needs(layout: Mapping[str, Any]) -> list[SlotNeed]:
    """Every slot of the layout in page order, with the photo and crop it shows.

    Raises:
        LayoutShapeError: a slot has no photo, box or crop.
    """
    needs: list[SlotNeed] = []
    for number, page in enumerate(_pages(layout), start=1):
        for index, slot in enumerate(page.get('slots') or [], start=1):
            where = f'page {number} slot {index}'
            photo_key = slot.get('photo_key')
            if not isinstance(photo_key, int):
                raise LayoutShapeError(f'{where} has no photo')
            needs.append(
                SlotNeed(
                    page=number,
                    index=index,
                    slot_id=str(slot.get('slot_id', index)),
                    photo_key=photo_key,
                    box_mm=_box(slot.get('box_mm'), f'{where} box'),
                    crop=_box(slot.get('crop'), f'{where} crop'),
                    fit=str(slot.get('fit', 'fill')),
                )
            )
    return needs


def _crop_pixels(need: SlotNeed, size: tuple[int, int]) -> tuple[float, float]:
    """The pixels of the crop's own region of a photo of ``size`` (the engine never enlarges)."""
    width, height = size
    return ((need.crop[2] - need.crop[0]) * width, (need.crop[3] - need.crop[1]) * height)


def inscribed(aspect: float, box: Box) -> Box:
    """The largest box of ``aspect`` (width over height) inside ``box``, centred."""
    w, h = box[2] - box[0], box[3] - box[1]
    fw, fh = (w, w / aspect) if aspect >= w / h else (h * aspect, h)
    x, y = box[0] + (w - fw) / 2, box[1] + (h - fh) / 2
    return round_box((x, y, x + fw, y + fh))


def _picture_box(need: SlotNeed, size: tuple[int, int]) -> Box:
    """Where the slot's picture lies on the page: the box, or for ``whole`` the photo's shape inside it."""
    if need.fit != 'whole':
        return need.box_mm
    crop_w, crop_h = _crop_pixels(need, size)
    return inscribed(crop_w / crop_h, need.box_mm)


def _shown_mm(need: SlotNeed, size: tuple[int, int]) -> float:
    """The long side of the picture on paper."""
    shown = _picture_box(need, size)
    return max(shown[2] - shown[0], shown[3] - shown[1])


def ladder_px(need: SlotNeed, size: tuple[int, int]) -> int:
    """The long side the engine is asked for: the lowest ladder rung that holds 300 ppi in the slot, or all
    of the crop's own pixels when it holds fewer (the same rule as the layout's resolution)."""
    crop_w, crop_h = _crop_pixels(need, size)
    needed = math.ceil(inches(_shown_mm(need, size)) * PPI_OK - _EDGE)
    return ladder_side(needed, round(max(crop_w, crop_h)))


def resolution(need: SlotNeed, size: tuple[int, int]) -> tuple[float, str]:
    """The ppi the slot prints at and its level: the crop's own pixels, capped by what is asked of the engine
    (it never enlarges), over the picture's long side on paper."""
    crop_w, crop_h = _crop_pixels(need, size)
    pixels = min(max(crop_w, crop_h), ladder_px(need, size))
    ppi = ppi_of(pixels, inches(_shown_mm(need, size)))
    return round(ppi, 1), level_of(ppi)


def _shift(box: Box, bleed: float) -> list[float]:
    return [
        round_mm(box[0] + bleed),
        round_mm(box[1] + bleed),
        round_mm(box[2] + bleed),
        round_mm(box[3] + bleed),
    ]


def _contains(outer: Box, inner: Box) -> bool:
    return (
        outer[0] <= inner[0] + _EDGE
        and outer[1] <= inner[1] + _EDGE
        and outer[2] >= inner[2] - _EDGE
        and outer[3] >= inner[3] - _EDGE
    )


def _shapes(page: Mapping[str, Any], bleed: float, where: str) -> list[dict[str, Any]]:
    """Opaque rectangles; one with no fill takes the colour already under it (the program needs a fill
    and a page has no transparency)."""
    items: list[dict[str, Any]] = []
    drawn: list[tuple[Box, str]] = []
    for index, shape in enumerate(page.get('shapes') or [], start=1):
        box = _box(shape.get('box_mm'), f'{where} shape {index} box')
        fill = shape.get('fill')
        if fill is None:
            fill = next((c for b, c in reversed(drawn) if _contains(b, box)), DEFAULT_PAPER)
        drawn.append((box, fill))
        items.append(
            {
                'shape': {
                    'box_mm': _shift(box, bleed),
                    'fill': fill,
                    'stroke': shape.get('stroke'),
                    'stroke_pt': float(shape.get('stroke_pt') or 0.0),
                }
            }
        )
    return items


def _texts(page: Mapping[str, Any], bleed: float, where: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for index, text in enumerate(page.get('texts') or [], start=1):
        if not str(text.get('text', '')).strip():
            continue
        items.append(
            {
                'text': {
                    'text': text['text'],
                    'box_mm': _shift(_box(text.get('box_mm'), f'{where} text {index} box'), bleed),
                    'font': text['font'],
                    'size_pt': float(text['size_pt']),
                    'min_size_pt': float(text['min_size_pt']),
                    'align': text['align'],
                    'colour': text['colour'],
                }
            }
        )
    return items


def _page(
    number: int,
    page: Mapping[str, Any],
    needs: Sequence[SlotNeed],
    sizes: Mapping[int, tuple[int, int]],
) -> dict[str, Any]:
    where = f'page {number}'
    try:
        trim_w, trim_h = (float(v) for v in page['trim_mm'])
        bleed = float(page['bleed_mm'])
    except (KeyError, TypeError, ValueError):
        raise LayoutShapeError(f'{where} has no trim size or bleed') from None
    media_w, media_h = round_mm(trim_w + 2 * bleed), round_mm(trim_h + 2 * bleed)
    pictures = [
        {
            'image': {
                'file': need.file,
                'box_mm': _shift(_picture_box(need, sizes[need.photo_key]), bleed),
            }
        }
        for need in needs
        if need.page == number
    ]
    return {
        'media_mm': [media_w, media_h],
        'trim_mm': [
            round_mm(bleed),
            round_mm(bleed),
            round_mm(bleed + trim_w),
            round_mm(bleed + trim_h),
        ],
        'bleed_mm': [0.0, 0.0, media_w, media_h],
        'items': [*_shapes(page, bleed, where), *pictures, *_texts(page, bleed, where)],
    }


def render_document(
    layout: Mapping[str, Any],
    *,
    title: str,
    standard: str,
    document_id: str,
    created: dt.datetime,
    sizes: Mapping[int, tuple[int, int]],
) -> dict[str, Any]:
    """The ``print_render/1`` document of ``layout``.

    ``sizes`` is each photo's stored ``(width, height)`` by photo key; ``document_id`` the hyphenated UUID
    kept through re-exports; ``created`` is read as UTC to the second.

    Raises:
        LayoutShapeError: the layout lacks a field, or ``standard`` is not one the program writes.
        KeyError: a photo of the layout has no size.
    """
    if standard not in OUTPUT_INTENT:
        raise LayoutShapeError(f'the standard {standard!r} is not one the program writes')
    needs = slot_needs(layout)
    return {
        'version': RENDER_VERSION,
        'standard': standard,
        'output_intent': OUTPUT_INTENT[standard],
        'title': title.strip() or _FALLBACK_TITLE,
        'document_id': document_id,
        'created': created.astimezone(dt.UTC).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'pages': [
            _page(number, page, needs, sizes) for number, page in enumerate(_pages(layout), start=1)
        ],
    }
