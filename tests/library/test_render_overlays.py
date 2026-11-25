"""The title card, the end card and the caption overlay: drawn on an empty canvas, inside the frame."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PIL import Image

from src.services.library.render import overlays


if TYPE_CHECKING:
    from pathlib import Path

LANDSCAPE = (1920, 1080)
PORTRAIT = (1080, 1920)
LONG = 'A very long caption about the whole weekend by the sea with everyone there ' * 4


def _opened(path: Path) -> Image.Image:
    image = Image.open(path)
    image.load()
    return image


def _colours(image: Image.Image) -> int:
    found = image.getcolors(maxcolors=1 << 20)
    assert found is not None
    return len(found)


def test_a_title_card_is_the_preset_size_with_text_on_a_plain_background(tmp_path: Path) -> None:
    out = tmp_path / 'title.png'
    overlays.title_card(out, LANDSCAPE, 'Summer 2024', 'Seaside')
    image = _opened(out)
    assert image.size == LANDSCAPE
    assert image.mode == 'RGB'
    assert image.getpixel((2, 2)) == overlays.CARD_BACKGROUND
    assert _colours(image) > 1


def test_a_title_card_without_a_subtitle_still_draws_the_title(tmp_path: Path) -> None:
    out = tmp_path / 'title.png'
    overlays.title_card(out, PORTRAIT, 'Just a title', None)
    assert _colours(_opened(out)) > 1


def test_an_end_card_draws_every_line_inside_the_frame(tmp_path: Path) -> None:
    out = tmp_path / 'end.png'
    lines = ('Music: Nocturne by A. Dunn, CC BY 4.0', 'Made with OpenProcessor')
    overlays.end_card(out, LANDSCAPE, lines)
    image = _opened(out)
    assert image.size == LANDSCAPE
    box = image.convert('L').point(lambda v: 255 if v > 100 else 0).getbbox()
    assert box is not None
    left, top, right, bottom = box
    assert left >= overlays.margin(LANDSCAPE)
    assert right <= LANDSCAPE[0] - overlays.margin(LANDSCAPE)
    assert 0 < top < bottom < LANDSCAPE[1]


def test_a_caption_overlay_is_transparent_everywhere_but_the_lower_third(tmp_path: Path) -> None:
    out = tmp_path / 'caption.png'
    assert overlays.caption_overlay(out, LANDSCAPE, 'Day one', 'Arriving at the harbour') is True
    image = _opened(out)
    assert image.mode == 'RGBA'
    assert image.size == LANDSCAPE
    box = image.getchannel('A').getbbox()
    assert box is not None
    assert box[1] >= LANDSCAPE[1] * 2 // 3
    assert image.getchannel('A').getpixel((0, 0)) == 0


def test_a_long_caption_wraps_and_stays_inside_the_margins(tmp_path: Path) -> None:
    out = tmp_path / 'caption.png'
    overlays.caption_overlay(out, PORTRAIT, None, LONG)
    box = _opened(out).getchannel('A').getbbox()
    assert box is not None
    assert box[0] >= overlays.margin(PORTRAIT)
    assert box[2] <= PORTRAIT[0] - overlays.margin(PORTRAIT)
    assert box[3] <= PORTRAIT[1] - overlays.margin(PORTRAIT)


def test_a_shot_with_neither_title_nor_caption_gets_no_file(tmp_path: Path) -> None:
    out = tmp_path / 'caption.png'
    assert overlays.caption_overlay(out, LANDSCAPE, None, None) is False
    assert overlays.caption_overlay(out, LANDSCAPE, '  ', '') is False
    assert not out.exists()
