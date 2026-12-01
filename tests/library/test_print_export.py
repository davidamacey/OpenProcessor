"""The print export: the cut of each slot's crop, the render document, the job and the routes."""

from __future__ import annotations

import asyncio
import datetime as dt
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from src.services.curation.derived_files import CropCut, DerivedBusyError, DerivedPhoto
from src.services.library.prints import render_document
from src.services.library.render import crops


if TYPE_CHECKING:
    from collections.abc import Sequence

BOX_A = (0.1, 0.1, 0.6, 0.4)
BOX_B = (0.2, 0.15, 0.7, 0.45)


class Engine:
    """Stands for ``crop_store_keys``: records each call and names a file per cut."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[CropCut]]] = []

    async def __call__(self, photo: DerivedPhoto, cuts: Sequence[CropCut]) -> list[str]:
        self.calls.append((photo.image_id, list(cuts)))
        return [f'store/{photo.image_id}/{c.name}' for c in cuts]


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch) -> Engine:
    fake = Engine()
    monkeypatch.setattr(crops, 'crop_store_keys', fake)
    monkeypatch.setattr(crops, 'served_file', lambda key: Path('/files') / key)
    monkeypatch.setattr(crops, 'RETRY_AFTER_SECONDS', 0)
    return fake


def _want(image_id: str, box: tuple[float, float, float, float], side: int) -> crops.CutWant:
    return crops.CutWant(DerivedPhoto(image_id, f'/photos/{image_id}.jpg'), box, side)


def test_each_want_is_cut_at_its_own_side_and_a_photo_is_one_engine_call(engine: Engine) -> None:
    wants = [_want('a', BOX_A, 1800), _want('b', BOX_B, 1200), _want('a', BOX_B, 3000)]
    made = asyncio.run(crops.cut_files(wants))
    assert [call[0] for call in engine.calls] == ['a', 'b']
    assert [(c.box, c.max_side) for c in engine.calls[0][1]] == [(BOX_A, 1800), (BOX_B, 3000)]
    assert [p.parts[3] for p in made.files] == ['a', 'b', 'a']
    assert made.new == []


def test_cut_files_names_the_files_that_did_not_exist_before_the_engine_ran(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    here = CropCut(BOX_A, max_side=1800)

    async def missing(photo: DerivedPhoto, cuts: Sequence[CropCut]) -> list[CropCut]:
        return [c for c in cuts if c != here]

    monkeypatch.setattr(crops, 'missing_crop_cuts', missing)
    wants = [_want('a', BOX_A, 1800), _want('a', BOX_B, 1800), _want('a', BOX_B, 1800)]
    made = asyncio.run(crops.cut_files(wants, track_new=True))
    assert made.new == [crops.NewCut('a', CropCut(BOX_B, max_side=1800).name)]


def test_a_busy_engine_is_waited_for_by_cut_files_too(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = {'n': 0}
    real = engine.__call__

    async def busy_once(photo: DerivedPhoto, cuts: Sequence[CropCut]) -> list[str]:
        calls['n'] += 1
        if calls['n'] == 1:
            raise DerivedBusyError('busy')
        return await real(photo, cuts)

    monkeypatch.setattr(crops, 'crop_store_keys', busy_once)
    made = asyncio.run(crops.cut_files([_want('a', BOX_A, 1800)]))
    assert calls['n'] == 2
    assert len(made.files) == 1


# === the render document: the stored layout as the print program reads it ===

CREATED = dt.datetime(2026, 12, 4, 10, 15, tzinfo=dt.UTC)
DOCUMENT_ID = '01934f2e-7b1c-4a3d-8e52-4c0d9a6b1f10'


def _slot(
    slot_id: str, photo_key: int, box: list[float], crop: list[float], fit: str = 'fill'
) -> dict[str, Any]:
    return {
        'slot_id': slot_id, 'box_mm': box, 'photo_key': photo_key, 'crop': crop, 'fit': fit,
        'locked': False,
    }  # fmt: skip


def _page(slots: list[dict[str, Any]], **more: Any) -> dict[str, Any]:
    return {
        'page_id': 'p1', 'role': 'photos', 'template_id': 't', 'slots': slots, 'texts': [],
        'shapes': [], 'trim_mm': [210.0, 216.0], 'bleed_mm': 3.0, 'safe_mm': 10.0,
        'gutter_mm': 0.0, 'side': 'right', **more,
    }  # fmt: skip


def _render(
    layout: dict[str, Any], sizes: dict[int, tuple[int, int]], **more: Any
) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        'title': 'Summer in Lisbon', 'standard': 'pdf_x4', 'document_id': DOCUMENT_ID,
        'created': CREATED, 'sizes': sizes,
    }  # fmt: skip
    return render_document.render_document(layout, **{**arguments, **more})


def test_a_page_counts_from_the_media_box_and_lists_shapes_then_pictures_then_texts() -> None:
    page = _page(
        [_slot('s1', 7, [-3.0, -3.0, 213.0, 147.0], [0.0, 0.0, 1.0, 1.0])],
        shapes=[{'box_mm': [-3.0, -3.0, 213.0, 219.0], 'fill': '#ffffff', 'stroke': None, 'stroke_pt': 0.0}],
        texts=[
            {
                'text_id': 't1', 'role': 'caption', 'text': 'Alfama, June 14', 'font': 'sans',
                'box_mm': [20.0, 160.0, 196.0, 175.0], 'size_pt': 11.0, 'min_size_pt': 8.0,
                'align': 'centre', 'colour': '#1f2328', 'editable': True, 'max_chars': 80,
            },
            {
                'text_id': 't2', 'role': 'date', 'text': '  ', 'font': 'sans',
                'box_mm': [20.0, 180.0, 196.0, 190.0], 'size_pt': 9.0, 'min_size_pt': 8.0,
                'align': 'left', 'colour': '#1f2328', 'editable': True, 'max_chars': 20,
            },
        ],
    )  # fmt: skip
    document = _render({'pages': [page]}, {7: (3200, 1500)})
    assert document['version'] == 1
    assert document['standard'] == 'pdf_x4'
    assert document['output_intent'] == 'fogra39'
    assert document['document_id'] == DOCUMENT_ID
    assert document['created'] == '2026-12-04T10:15:00Z'
    [out] = document['pages']
    assert out['media_mm'] == [216.0, 222.0]
    assert out['trim_mm'] == [3.0, 3.0, 213.0, 219.0]
    assert out['bleed_mm'] == [0.0, 0.0, 216.0, 222.0]
    kinds = [next(iter(item)) for item in out['items']]
    assert kinds == ['shape', 'image', 'text']
    assert out['items'][0]['shape']['box_mm'] == [0.0, 0.0, 216.0, 222.0]
    assert out['items'][1]['image'] == {'file': 'p001_s1.jpg', 'box_mm': [0.0, 0.0, 216.0, 150.0]}
    assert out['items'][2]['text']['box_mm'] == [23.0, 163.0, 199.0, 178.0]


def test_a_page_without_bleed_has_equal_boxes() -> None:
    page = _page([_slot('s1', 1, [0.0, 0.0, 210.0, 216.0], [0.0, 0.0, 1.0, 1.0])], bleed_mm=0.0)
    [out] = _render({'pages': [page]}, {1: (2100, 2160)})['pages']
    assert out['media_mm'] == [210.0, 216.0]
    assert out['trim_mm'] == out['bleed_mm'] == [0.0, 0.0, 210.0, 216.0]


def test_a_whole_slot_shows_the_photo_in_its_own_shape_centred_in_the_box() -> None:
    slot = _slot('s1', 1, [20.0, 20.0, 120.0, 100.0], [0.0, 0.0, 1.0, 1.0], fit='whole')
    [out] = _render({'pages': [_page([slot], bleed_mm=0.0)]}, {1: (2000, 1000)})['pages']
    # a 2:1 photo in a 100 x 80 box: 100 wide, 50 high, centred
    assert out['items'][0]['image']['box_mm'] == [20.0, 35.0, 120.0, 85.0]


def test_a_shape_without_a_fill_takes_the_colour_under_it_else_paper() -> None:
    page = _page(
        [],
        shapes=[
            {'box_mm': [0.0, 0.0, 50.0, 50.0], 'fill': None, 'stroke': '#b0b0b0', 'stroke_pt': 0.25},
            {'box_mm': [-3.0, -3.0, 213.0, 219.0], 'fill': '#f3e9d2', 'stroke': None, 'stroke_pt': 0.0},
            {'box_mm': [10.0, 10.0, 20.0, 20.0], 'fill': None, 'stroke': '#b0b0b0', 'stroke_pt': 0.25},
        ],
    )  # fmt: skip
    [out] = _render({'pages': [page]}, {})['pages']
    assert [i['shape']['fill'] for i in out['items']] == ['#ffffff', '#f3e9d2', '#f3e9d2']


def test_a_plain_pdf_has_no_output_intent() -> None:
    page = _page([_slot('s1', 1, [0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 1.0, 1.0])])
    document = _render({'pages': [page]}, {1: (100, 100)}, standard='pdf_plain')
    assert document['standard'] == 'pdf_plain'
    assert document['output_intent'] is None


def test_an_unknown_standard_or_a_layout_without_pages_is_refused() -> None:
    page = _page([])
    with pytest.raises(render_document.LayoutShapeError):
        _render({'pages': [page]}, {}, standard='pdf_x1a')
    with pytest.raises(render_document.LayoutShapeError):
        _render({'pages': []}, {})


def test_the_slots_are_listed_in_page_order_with_safe_file_names() -> None:
    layout = {
        'pages': [
            _page([_slot('a', 1, [0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 1.0, 1.0])]),
            _page(
                [
                    _slot('b', 2, [0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 1.0, 1.0]),
                    _slot('c', 1, [10.0, 0.0, 20.0, 10.0], [0.0, 0.0, 0.5, 1.0]),
                ]
            ),
        ]
    }
    needs = render_document.slot_needs(layout)
    assert [(n.page, n.index, n.slot_id, n.file) for n in needs] == [
        (1, 1, 'a', 'p001_s1.jpg'),
        (2, 1, 'b', 'p002_s1.jpg'),
        (2, 2, 'c', 'p002_s2.jpg'),
    ]
    assert render_document.photo_keys(layout) == [1, 2]


def _need(box: list[float], crop: list[float], fit: str = 'fill') -> render_document.SlotNeed:
    layout = {'pages': [_page([_slot('s', 1, box, crop, fit)])]}
    return render_document.slot_needs(layout)[0]


def test_the_crop_is_asked_at_the_lowest_ladder_rung_that_holds_300_ppi() -> None:
    # a 216 mm side is 8.5 inches: 2,551 pixels at 300 ppi, so the 3,000 rung
    need = _need([-3.0, -3.0, 213.0, 147.0], [0.0, 0.0, 1.0, 1.0])
    assert render_document.ladder_px(need, (6000, 4000)) == 3000
    assert render_document.ladder_px(need, (3200, 2400)) == 3000


def test_the_crop_is_never_asked_above_the_pixels_the_photo_has() -> None:
    need = _need([-3.0, -3.0, 213.0, 147.0], [0.0, 0.0, 0.5, 1.0])
    # half of a 1,000 pixel wide photo is 500 pixels: the lowest rung holds them
    assert render_document.ladder_px(need, (1000, 400)) == 600


def test_the_ladder_of_a_whole_slot_follows_the_photo_inside_the_box() -> None:
    # 2:1 photo in a 100 x 80 mm box: shown 100 mm = 3.94 in = 1,181 px: the 1,200 rung
    need = _need([20.0, 20.0, 120.0, 100.0], [0.0, 0.0, 1.0, 1.0], fit='whole')
    assert render_document.ladder_px(need, (4000, 2000)) == 1200
