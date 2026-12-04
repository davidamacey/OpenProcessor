"""Captions printed over a photo are readable: the render document is corrected from the crop's own pixels."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from PIL import Image

from src.domain import print_contrast as pc
from src.services.library.prints import caption_contrast


if TYPE_CHECKING:
    from pathlib import Path


def _document(colour: str = '#ffffff') -> dict[str, Any]:
    return {
        'pages': [
            {
                'items': [
                    {'shape': {'box_mm': [0, 0, 100, 100], 'fill': '#ffffff'}},
                    {'image': {'file': 'p001_s1.jpg', 'box_mm': [0, 0, 100, 100]}},
                    {
                        'text': {
                            'text': 'June 14, 2020',
                            'box_mm': [0, 90, 100, 100],
                            'colour': colour,
                        }
                    },
                ]
            },
            {
                'items': [
                    {'text': {'text': 'Alone', 'box_mm': [0, 90, 100, 100], 'colour': '#ffffff'}}
                ]
            },
        ]
    }


def _jpeg(folder: Path, colour: tuple[int, int, int]) -> None:
    Image.new('RGB', (200, 200), colour).save(folder / 'p001_s1.jpg')


def _texts(document: dict[str, Any], page: int) -> list[dict[str, Any]]:
    return [i['text'] for i in document['pages'][page]['items'] if 'text' in i]


def test_a_white_caption_on_a_pale_sky_is_set_dark(tmp_path: Path) -> None:
    _jpeg(tmp_path, (205, 225, 245))
    document = _document()
    assert caption_contrast.apply(document, tmp_path) == 1
    assert _texts(document, 0)[0]['colour'] == pc.DARK
    assert len(document['pages'][0]['items']) == 3  # no backing needed


def test_a_caption_on_a_dark_photo_is_left_as_it_was(tmp_path: Path) -> None:
    _jpeg(tmp_path, (20, 30, 40))
    document = _document()
    assert caption_contrast.apply(document, tmp_path) == 0
    assert _texts(document, 0)[0]['colour'] == '#ffffff'


def test_a_caption_on_a_mid_tone_gets_an_opaque_backing_drawn_just_before_it(
    tmp_path: Path,
) -> None:
    _jpeg(tmp_path, (122, 122, 122))
    document = _document()
    caption_contrast.apply(document, tmp_path)
    items = document['pages'][0]['items']
    index = next(
        i for i, item in enumerate(items) if item.get('text', {}).get('text') == 'June 14, 2020'
    )
    backing = items[index - 1]['shape']
    assert backing['box_mm'] == [0, 90, 100, 100]
    assert backing['fill'] != items[index]['text']['colour']


def test_text_that_lies_on_no_photo_is_never_touched(tmp_path: Path) -> None:
    _jpeg(tmp_path, (205, 225, 245))
    document = _document()
    caption_contrast.apply(document, tmp_path)
    assert _texts(document, 1)[0]['colour'] == '#ffffff'
