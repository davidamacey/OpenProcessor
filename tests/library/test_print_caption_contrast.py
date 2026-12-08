"""Captions printed over a photo are readable: the render document is corrected from the crop's own pixels."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from fakes.pil_ground import ground_of
from PIL import Image

from src.domain import print_contrast as pc
from src.services.library.prints import caption_contrast


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from src.clients.print_engine import GroundAsk


def _caption(colour: str, box: list[float]) -> dict[str, Any]:
    return {
        'text': 'June 14, 2020',
        'box_mm': box,
        'colour': colour,
        'size_pt': 11.0,
        'align': 'left',
    }


def _document(colour: str = '#ffffff') -> dict[str, Any]:
    return {
        'pages': [
            {
                'items': [
                    {'shape': {'box_mm': [0, 0, 100, 100], 'fill': '#ffffff'}},
                    {'image': {'file': 'p001_s1.jpg', 'box_mm': [0, 0, 100, 100]}},
                    {'text': _caption(colour, [0, 90, 100, 100])},
                ]
            },
            {'items': [{'text': _caption('#ffffff', [0, 90, 100, 100]) | {'text': 'Alone'}}]},
        ]
    }


def _jpeg(folder: Path, colour: tuple[int, int, int]) -> None:
    Image.new('RGB', (200, 200), colour).save(folder / 'p001_s1.jpg')


def _texts(document: dict[str, Any], page: int) -> list[dict[str, Any]]:
    return [i['text'] for i in document['pages'][page]['items'] if 'text' in i]


def test_a_white_caption_on_a_pale_sky_is_set_dark(tmp_path: Path) -> None:
    _jpeg(tmp_path, (205, 225, 245))
    document = _document()
    assert caption_contrast.apply(document, ground_of(tmp_path)) == 1
    assert _texts(document, 0)[0]['colour'] == pc.DARK
    assert len(document['pages'][0]['items']) == 3  # no backing needed


def test_a_caption_on_a_dark_photo_is_left_as_it_was(tmp_path: Path) -> None:
    _jpeg(tmp_path, (20, 30, 40))
    document = _document()
    assert caption_contrast.apply(document, ground_of(tmp_path)) == 0
    assert _texts(document, 0)[0]['colour'] == '#ffffff'


def test_a_caption_on_a_mid_tone_gets_an_opaque_backing_drawn_just_before_it(
    tmp_path: Path,
) -> None:
    _jpeg(tmp_path, (122, 122, 122))
    document = _document()
    caption_contrast.apply(document, ground_of(tmp_path))
    items = document['pages'][0]['items']
    index = next(
        i for i, item in enumerate(items) if item.get('text', {}).get('text') == 'June 14, 2020'
    )
    backing = items[index - 1]['shape']
    assert backing['box_mm'][2] < 100  # it backs the words, not the whole strip
    assert 80 < backing['box_mm'][1] <= 90
    assert backing['fill'] != items[index]['text']['colour']


def test_text_that_lies_on_no_photo_is_never_touched(tmp_path: Path) -> None:
    _jpeg(tmp_path, (205, 225, 245))
    document = _document()
    caption_contrast.apply(document, ground_of(tmp_path))
    assert _texts(document, 1)[0]['colour'] == '#ffffff'


def _split_jpeg(folder: Path, left: int, right: int) -> None:
    image = Image.new('RGB', (200, 200), (right,) * 3)
    image.paste((left,) * 3, (0, 0, 100, 200))
    image.save(folder / 'p001_s1.jpg')


def test_only_the_ground_under_the_words_counts_not_the_whole_wide_strip(tmp_path: Path) -> None:
    _split_jpeg(tmp_path, left=10, right=240)  # dark where the words are, pale far to the right
    document = _document()
    caption_contrast.apply(document, ground_of(tmp_path))
    assert _texts(document, 0)[0]['colour'] == '#ffffff'
    assert len(document['pages'][0]['items']) == 3


def test_a_caption_over_a_busy_dark_photo_with_bright_flecks_gets_a_backing(
    tmp_path: Path,
) -> None:
    image = Image.new('RGB', (200, 200), (6, 6, 6))
    for x in range(0, 200, 8):
        for y in range(160, 200, 8):
            if (x // 8 + y // 8) % 4 == 0:
                image.paste((250, 250, 250), (x, y, x + 6, y + 6))
    image.save(tmp_path / 'p001_s1.jpg')
    document = _document()
    caption_contrast.apply(document, ground_of(tmp_path))
    kinds = [next(iter(i)) for i in document['pages'][0]['items']]
    assert kinds == ['shape', 'image', 'shape', 'text']


def test_a_caption_over_a_pale_wall_with_a_light_pattern_is_set_dark(tmp_path: Path) -> None:
    image = Image.new('RGB', (200, 200), (214, 208, 196))
    for x in range(0, 200, 10):
        image.paste((228, 222, 210), (x, 150, x + 5, 200))
    image.save(tmp_path / 'p001_s1.jpg')
    document = _document()
    caption_contrast.apply(document, ground_of(tmp_path))
    assert _texts(document, 0)[0]['colour'] == pc.DARK


def test_the_ground_of_every_caption_is_asked_in_one_call_as_fractions_of_the_crop() -> None:
    asked: list[list[GroundAsk]] = []

    def ground(asks: Sequence[GroundAsk]) -> list[list[float]]:
        asked.append(list(asks))
        return [[0.0] * (a.cols * a.rows) for a in asks]

    caption_contrast.apply(_document(), ground)
    [[ask]] = asked  # the page with no picture asks nothing
    assert ask.file == 'p001_s1.jpg'
    assert 0.0 <= ask.left < ask.right < 1.0
    assert ask.top == pytest.approx(0.885)  # the caption box starts at 90 mm, less the 1.5 mm pad
    assert ask.top < ask.bottom <= 1.0
    assert ask.cols * ask.rows > 1


def test_a_document_with_no_caption_on_a_picture_asks_for_no_ground() -> None:
    def ground(asks: Sequence[GroundAsk]) -> list[list[float]]:
        raise AssertionError(f'asked {asks}')

    document = {'pages': [{'items': [{'image': {'file': 'a.jpg', 'box_mm': [0, 0, 10, 10]}}]}]}
    assert caption_contrast.apply(document, ground) == 0


def test_an_answer_that_is_not_one_grid_per_caption_is_refused() -> None:
    with pytest.raises(ValueError, match='asked'):
        caption_contrast.apply(_document(), lambda _asks: [])
