"""Prints, collage and contact sheet layouts (chapter 12, L-LO2)."""

from __future__ import annotations

import math
import random

import pytest

from src.domain import print_sheets as ps
from src.domain.framing import PhotoSubject
from src.domain.print_geometry import PPI_OK, Box, Page, inches, load_catalogue
from src.domain.print_layout import BookPhoto, load_templates


_CATALOGUE = load_catalogue()
OFFICE = _CATALOGUE.profile('office')
SHOP = _CATALOGUE.profile('shop_bleed')
A4 = _CATALOGUE.page_size('a4_portrait')
A4_WIDE = _CATALOGUE.page_size('a4_landscape')
SIZE_IDS = [s.print_size_id for s in _CATALOGUE.print_sizes]
_ASPECT_TOL = 0.005


def _photo(key: int, width: int = 6000, height: int = 4000, faces: tuple = ()) -> BookPhoto:
    return BookPhoto(key, PhotoSubject(width, height, faces=faces))


def _mixed(n: int, seed: int) -> list[BookPhoto]:
    rng = random.Random(seed)
    shapes = [(6000, 4000), (4000, 6000), (4000, 3000), (3000, 4000), (4000, 4000), (6000, 2500)]
    return [_photo(i + 1, *rng.choice(shapes)) for i in range(n)]


def _contains(outer: Box, inner: Box, tol: float = 1e-6) -> bool:
    return (
        outer[0] - tol <= inner[0]
        and outer[1] - tol <= inner[1]
        and inner[2] <= outer[2] + tol
        and inner[3] <= outer[3] + tol
    )


def _crop_pixel_aspect(page: Page, photo: BookPhoto) -> float:
    [slot] = page.slots
    c = slot.crop
    s = photo.subject
    return ((c[2] - c[0]) * s.width) / ((c[3] - c[1]) * s.height)


# --- prints ---------------------------------------------------------------------------------


def test_one_page_per_photo_and_size_in_the_order_of_the_photos() -> None:
    photos = _mixed(3, 1)
    out = ps.layout_prints(photos, _CATALOGUE, ['4x6_in', '5x7_in'], 0.0)
    assert len(out.pages) == 6
    assert [p.slots[0].photo_key for p in out.pages] == [1, 1, 2, 2, 3, 3]
    assert len({p.page_id for p in out.pages}) == 6
    assert {p.role for p in out.pages} == {'photos'}
    assert {p.template_id for p in out.pages} == {'prints_one'}


@pytest.mark.parametrize('size_id', SIZE_IDS)
def test_the_pixel_targets_are_the_size_in_inches_times_300(size_id: str) -> None:
    size = _CATALOGUE.print_size(size_id)
    for photo in (_photo(1, 6000, 4000), _photo(2, 4000, 6000)):
        out = ps.layout_prints([photo], _CATALOGUE, [size_id], 0.0)
        [target] = out.targets
        long_in, short_in = (
            inches(max(size.width_mm, size.height_mm)),
            inches(min(size.width_mm, size.height_mm)),
        )
        long_px, short_px = round(long_in * PPI_OK), round(short_in * PPI_OK)
        assert sorted(target, reverse=True) == [long_px, short_px]


def test_the_orientation_follows_the_photo() -> None:
    wide, tall, square = _photo(1, 6000, 4000), _photo(2, 4000, 6000), _photo(3, 4000, 4000)
    out = ps.layout_prints([wide, tall, square], _CATALOGUE, ['4x6_in'], 0.0)
    shapes = [(p.frame.trim_w_mm > p.frame.trim_h_mm) for p in out.pages]
    assert shapes == [True, False, False]
    assert out.pages[0].frame.trim_w_mm == pytest.approx(152.4)
    assert out.targets[0] == (1800, 1200)
    assert out.targets[1] == (1200, 1800)


@pytest.mark.parametrize('size_id', SIZE_IDS)
def test_the_crop_has_the_aspect_of_the_slot_within_half_a_percent(size_id: str) -> None:
    photos = _mixed(12, 5)
    out = ps.layout_prints(photos, _CATALOGUE, [size_id], 0.0)
    for page, photo in zip(out.pages, photos, strict=True):
        [slot] = page.slots
        assert slot.fit == 'fill'
        w, h = slot.box_mm[2] - slot.box_mm[0], slot.box_mm[3] - slot.box_mm[1]
        assert _crop_pixel_aspect(page, photo) == pytest.approx(w / h, rel=_ASPECT_TOL)


def test_a_slot_with_no_border_fills_the_page_and_has_no_bleed_or_margin() -> None:
    [page] = ps.layout_prints([_photo(1)], _CATALOGUE, ['4x6_in'], 0.0).pages
    assert page.slots[0].box_mm == (0.0, 0.0, 152.4, 101.6)
    assert page.frame.bleed_mm == 0.0
    assert page.frame.safe_box == page.frame.trim_box


@pytest.mark.parametrize('border', [1.0, 3.5, 10.0])
def test_a_border_shrinks_the_slot_by_exactly_the_border_on_every_side(border: float) -> None:
    [page] = ps.layout_prints([_photo(1)], _CATALOGUE, ['5x7_in'], border).pages
    w, h = page.frame.trim_w_mm, page.frame.trim_h_mm
    assert page.slots[0].box_mm == pytest.approx(
        (border, border, w - border, h - border), abs=0.005
    )


def test_the_resolution_level_and_the_ladder_side_of_a_print_are_served() -> None:
    out = ps.layout_prints(
        [_photo(1, 6000, 4000), _photo(2, 800, 600)], _CATALOGUE, ['8x10_in'], 0.0
    )
    big, small = (p.slots[0] for p in out.pages)
    assert big.ppi_level == 'ok'
    assert big.ladder_px >= math.ceil(inches(254.0) * PPI_OK)
    assert small.ppi_level == 'low'
    assert small.ladder_px == 900


def test_a_face_that_no_crop_of_the_size_can_hold_shows_the_photo_whole() -> None:
    wide = PhotoSubject(6000, 4000, faces=((0.05, 0.3, 0.12, 0.5), (0.88, 0.3, 0.95, 0.5)))
    out = ps.layout_prints([BookPhoto(1, wide)], _CATALOGUE, ['8x10_in'], 0.0)
    assert out.pages[0].slots[0].fit == 'whole'
    assert [w.code for w in out.warnings] == ['photo_shown_whole']


def test_an_unknown_size_is_refused() -> None:
    with pytest.raises(ValueError, match='9x9'):
        ps.layout_prints([_photo(1)], _CATALOGUE, ['9x9_in'], 0.0)


def test_the_prints_template_is_data() -> None:
    ids = {t.template_id: t for t in load_templates() if t.kind == 'prints'}
    assert set(ids) == {'prints_one'}
    assert ids['prints_one'].n_photos == 1
