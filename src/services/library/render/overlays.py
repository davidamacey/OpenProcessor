"""The pictures a render draws itself: the title card, the end card and a shot's caption overlay.

Pillow draws on an empty canvas (``Image.new`` and ``ImageDraw``) and nothing here opens a photo
(``tests/library/test_no_python_pixels.py``). The files are PNGs that FFmpeg reads as still inputs:
a card is a full frame, a caption overlay is a transparent frame with a translucent band in the
lower part that FFmpeg's ``overlay`` filter lays on the shot. The font is Pillow's bundled one
(``ImageFont.load_default(size)``, https://pillow.readthedocs.io/en/stable/reference/ImageFont.html),
so the image needs no font package; it covers Latin text, and a character it lacks is drawn as its
missing-glyph box rather than failing the render.

Text is wrapped to the frame's margins by measuring it (``ImageDraw.textlength``); a caption longer
than :data:`MAX_CAPTION_LINES` lines is cut with three dots.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from PIL import Image, ImageDraw, ImageFont


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

Size = tuple[int, int]
Colour = tuple[int, ...]

CARD_BACKGROUND: Final = (16, 18, 24)
TEXT_COLOUR: Final = (245, 245, 245)
MUTED_COLOUR: Final = (190, 194, 204)
BAND_COLOUR: Final = (0, 0, 0, 150)
MARGIN_SHARE: Final = 0.06
"""Of the shorter side of the frame."""
LINE_SPACING: Final = 1.3
MAX_CAPTION_LINES: Final = 3
ELLIPSIS: Final = '...'
_TITLE_SHARE: Final = 0.07
_SUBTITLE_SHARE: Final = 0.04
_CREDIT_SHARE: Final = 0.035
_CHAPTER_SHARE: Final = 0.05
_CAPTION_SHARE: Final = 0.035
_BAND_PAD_SHARE: Final = 0.02
_BAND_RADIUS_SHARE: Final = 0.015


@dataclass(frozen=True)
class _Line:
    text: str
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont
    fill: Colour

    @property
    def height(self) -> int:
        _, top, _, bottom = self.font.getbbox('Ag')
        return round((bottom - top) * LINE_SPACING)


def margin(size: Size) -> int:
    """The space kept free at each edge, in pixels."""
    return round(min(size) * MARGIN_SHARE)


def _font(size: Size, share: float) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return ImageFont.load_default(max(8, round(min(size) * share)))


def _wrap(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    width: int,
) -> list[str]:
    """``text`` in lines no wider than ``width``; a word wider than a line breaks by letters."""
    lines: list[str] = []
    current = ''
    for token in text.split():
        trial = f'{current} {token}'.strip()
        if draw.textlength(trial, font=font) <= width:
            current = trial
            continue
        if current:
            lines.append(current)
        rest = token
        while draw.textlength(rest, font=font) > width:
            cut = len(rest)
            while cut > 1 and draw.textlength(rest[:cut], font=font) > width:
                cut -= 1
            lines.append(rest[:cut])
            rest = rest[cut:]
        current = rest
    if current:
        lines.append(current)
    return lines


def _fit(
    draw: ImageDraw.ImageDraw,
    lines: list[str],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    width: int,
    limit: int,
) -> list[str]:
    """The first ``limit`` lines, the last one cut with :data:`ELLIPSIS` when more followed."""
    if len(lines) <= limit:
        return lines
    last = lines[limit - 1]
    while last and draw.textlength(last + ELLIPSIS, font=font) > width:
        last = last[:-1]
    return [*lines[: limit - 1], last.rstrip() + ELLIPSIS]


def _lines(
    draw: ImageDraw.ImageDraw,
    blocks: Sequence[tuple[str, ImageFont.FreeTypeFont | ImageFont.ImageFont, Colour]],
    width: int,
) -> list[_Line]:
    return [
        _Line(line, font, fill)
        for text, font, fill in blocks
        for line in _wrap(draw, text, font, width)
    ]


def _draw_centred(draw: ImageDraw.ImageDraw, lines: Sequence[_Line], size: Size) -> None:
    y = (size[1] - sum(line.height for line in lines)) // 2
    for line in lines:
        x = (size[0] - draw.textlength(line.text, font=line.font)) / 2
        draw.text((x, y), line.text, font=line.font, fill=line.fill)
        y += line.height


def _card(
    path: Path,
    size: Size,
    blocks: Sequence[tuple[str, ImageFont.FreeTypeFont | ImageFont.ImageFont, Colour]],
) -> None:
    image = Image.new('RGB', size, CARD_BACKGROUND)
    draw = ImageDraw.Draw(image)
    _draw_centred(draw, _lines(draw, blocks, size[0] - 2 * margin(size)), size)
    image.save(path, 'PNG')


def title_card(path: Path, size: Size, title: str, subtitle: str | None) -> None:
    """The title card: the memory's title and, under it, its subtitle."""
    blocks = [(title, _font(size, _TITLE_SHARE), TEXT_COLOUR)]
    if subtitle and subtitle.strip():
        blocks.append((subtitle, _font(size, _SUBTITLE_SHARE), MUTED_COLOUR))
    _card(path, size, blocks)


def end_card(path: Path, size: Size, lines: Sequence[str]) -> None:
    """The end card: the credit lines the timeline names (the track's attribution)."""
    font = _font(size, _CREDIT_SHARE)
    _card(path, size, [(line, font, TEXT_COLOUR) for line in lines if line.strip()])


def caption_overlay(path: Path, size: Size, chapter_title: str | None, caption: str | None) -> bool:
    """A transparent frame with the shot's chapter title and caption on a translucent band in its
    lower part. ``False`` (and no file) when the shot has neither."""
    title = (chapter_title or '').strip()
    text = (caption or '').strip()
    if not title and not text:
        return False
    image = Image.new('RGBA', size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    edge = margin(size)
    pad = round(min(size) * _BAND_PAD_SHARE)
    width = size[0] - 2 * (edge + pad)
    shown: list[_Line] = []
    if title:
        font = _font(size, _CHAPTER_SHARE)
        wrapped = _fit(draw, _wrap(draw, title, font, width), font, width, 1)
        shown += [_Line(line, font, TEXT_COLOUR) for line in wrapped]
    if text:
        font = _font(size, _CAPTION_SHARE)
        wrapped = _fit(draw, _wrap(draw, text, font, width), font, width, MAX_CAPTION_LINES)
        shown += [_Line(line, font, MUTED_COLOUR if title else TEXT_COLOUR) for line in wrapped]
    height = sum(line.height for line in shown) + 2 * pad
    bottom = size[1] - edge - 1
    draw.rounded_rectangle(
        (edge, bottom - height + 1, size[0] - edge - 1, bottom),
        radius=round(min(size) * _BAND_RADIUS_SHARE),
        fill=BAND_COLOUR,
    )
    y = bottom - height + 1 + pad
    for line in shown:
        draw.text((edge + pad, y), line.text, font=line.font, fill=line.fill)
        y += line.height
    image.save(path, 'PNG')
    return True
