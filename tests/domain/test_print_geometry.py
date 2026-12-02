"""Print geometry: the profiles file, the page frame, the side of a book page, bleed growth."""

from __future__ import annotations

import copy
import typing

import pytest

from src.domain import print_geometry as g
from src.schemas.curation import library_prints as wire


def _catalogue() -> g.PrintCatalogue:
    return g.load_catalogue()


def test_the_four_profiles_are_served_by_id() -> None:
    cat = _catalogue()
    assert [p.profile_id for p in cat.profiles] == [
        'office', 'shop_bleed', 'prodigi_book', 'lulu_interior',
    ]  # fmt: skip
    assert cat.profile('prodigi_book').standard == 'pdf_x4'
    assert cat.profile('office').standard == 'pdf_plain'


def test_prodigi_has_no_bleed_covers_first_and_last_and_pages_in_twos() -> None:
    p = _catalogue().profile('prodigi_book')
    assert (p.bleed_mm, p.safe_mm, p.gutter_mm) == (0.0, 10.0, 6.0)
    assert (p.min_pages, p.max_pages, p.page_step) == (24, 300, 2)
    assert (p.cover_pages, p.first_page_side) == ('first_last', 'right')
    assert p.kinds == ('book',)
    assert p.checked_on == '2026-11-30'
    assert p.source_url is not None
    assert 'prodigi.com' in p.source_url


def test_lulu_has_an_eighth_inch_bleed_and_page_one_on_the_right() -> None:
    p = _catalogue().profile('lulu_interior')
    assert (p.bleed_mm, p.safe_mm, p.gutter_mm) == (3.175, 12.7, 5.08)
    assert (p.cover_pages, p.first_page_side) == ('none', 'right')
    assert (p.min_pages, p.max_pages, p.page_step) == (24, 800, 2)
    assert p.standard == 'pdf_plain'


def test_every_page_size_a_profile_names_exists_with_positive_sides() -> None:
    cat = _catalogue()
    for p in cat.profiles:
        assert p.page_size_ids
        for size_id in p.page_size_ids:
            size = cat.page_size(size_id)
            assert size.width_mm > 0
            assert size.height_mm > 0
    prodigi = [cat.page_size(i) for i in cat.profile('prodigi_book').page_size_ids]
    assert (210.0, 297.0) in {(s.width_mm, s.height_mm) for s in prodigi}
    assert (304.8, 304.8) in {(s.width_mm, s.height_mm) for s in prodigi}


def test_print_sizes_hold_the_seven_named_and_the_two_added() -> None:
    sizes = {s.print_size_id: (s.width_mm, s.height_mm) for s in _catalogue().print_sizes}
    assert sizes['4x6_in'] == (101.6, 152.4)
    assert sizes['8x12_in'] == (203.2, 304.8)
    assert sizes['12x18_in'] == (304.8, 457.2)
    assert sizes['20x30_cm'] == (200.0, 300.0)
    assert len(sizes) == 9
    assert len(sizes) <= wire.MAX_PRINT_SIZES


def test_the_literals_of_the_file_are_the_wire_literals() -> None:
    assert set(g.PRINT_KINDS) == set(typing.get_args(wire.PrintKind))
    assert set(g.STANDARDS) == set(typing.get_args(wire.PrintStandard))
    assert set(g.COVER_PAGES) == set(typing.get_args(wire.CoverPages))
    assert set(g.FIRST_PAGE_SIDES) == set(typing.get_args(wire.FirstPageSide))
    assert set(typing.get_args(g.Side)) == set(typing.get_args(wire.PageSide))


def _raw() -> dict[str, typing.Any]:
    return copy.deepcopy(g.read_catalogue_file())


@pytest.mark.parametrize(
    ('edit', 'message'),
    [
        (lambda r: r.update(surprise=1), 'surprise'),
        (lambda r: r['profiles'][0].update(surprise=1), 'surprise'),
        (lambda r: r['page_sizes'][0].update(surprise=1), 'surprise'),
        (lambda r: r['print_sizes'][0].update(surprise=1), 'surprise'),
        (lambda r: r['profiles'][0].pop('bleed_mm'), 'bleed_mm'),
        (lambda r: r['profiles'][0].update(standard='pdf_a'), 'standard'),
        (lambda r: r['profiles'][0].update(kinds=['poster']), 'kinds'),
        (lambda r: r['profiles'][0].update(page_size_ids=['nope']), 'nope'),
        (lambda r: r['profiles'][0].update(min_pages=9, max_pages=3), 'min_pages'),
        (lambda r: r['profiles'][0].update(bleed_mm=-1), 'bleed_mm'),
        (lambda r: r['profiles'][1].update(profile_id='office'), 'office'),
        (lambda r: r['page_sizes'][0].update(width_mm=0), 'width_mm'),
        (lambda r: r['profiles'][2].update(checked_on=None), 'source_url'),
    ],
)
def test_a_profiles_file_with_a_bad_key_or_value_is_refused(
    edit: typing.Callable[[dict[str, typing.Any]], object], message: str
) -> None:
    raw = _raw()
    edit(raw)
    with pytest.raises(g.PrintCatalogueError, match=message):
        g.parse_catalogue(raw)


def test_an_unknown_profile_or_size_id_is_an_error_that_names_it() -> None:
    with pytest.raises(g.PrintCatalogueError, match='ghost'):
        _catalogue().profile('ghost')
    with pytest.raises(g.PrintCatalogueError, match='ghost'):
        _catalogue().page_size('ghost')


def test_millimetres_and_inches_agree_and_round_to_a_hundredth() -> None:
    assert g.inches(25.4) == pytest.approx(1.0)
    assert g.to_mm(8.5) == pytest.approx(215.9)
    assert g.round_mm(1.23456) == 1.23
    assert g.round_box((0.001, 0.004, 10.006, 20.0049)) == (0.0, 0.0, 10.01, 20.0)


def test_the_frame_of_a_right_page_puts_the_gutter_on_its_left() -> None:
    p = _catalogue().profile('prodigi_book')
    a4 = _catalogue().page_size('a4_portrait')
    right = g.page_frame(p, a4, 'right')
    left = g.page_frame(p, a4, 'left')
    assert right.safe_box == (16.0, 10.0, 200.0, 287.0)
    assert left.safe_box == (10.0, 10.0, 194.0, 287.0)
    assert right.trim_box == (0.0, 0.0, 210.0, 297.0)
    assert right.bleed_box == (0.0, 0.0, 210.0, 297.0)


def test_a_single_page_has_no_gutter_and_a_bleed_page_reaches_past_the_trim() -> None:
    p = _catalogue().profile('lulu_interior')
    a4 = _catalogue().page_size('a4_portrait')
    single = g.page_frame(p, a4, 'single')
    assert single.gutter_mm == 0.0
    assert single.safe_box == (12.7, 12.7, 197.3, 284.3)
    assert single.bleed_box == (-3.175, -3.175, 213.175, 300.175)
    assert g.page_frame(p, a4, 'right').gutter_mm == 5.08


def test_the_live_area_is_the_safe_box_and_a_template_box_maps_into_it() -> None:
    p = _catalogue().profile('office')
    letter = _catalogue().page_size('letter_portrait')
    frame = g.page_frame(p, letter, 'single')
    assert frame.live_box((0.0, 0.0, 1.0, 1.0)) == frame.safe_box
    x0, y0, x1, y1 = frame.live_box((0.5, 0.0, 1.0, 0.5))
    assert x0 == pytest.approx((6.35 + 209.55) / 2)
    assert x1 == pytest.approx(209.55)
    assert y0 == pytest.approx(6.35)
    assert y1 == pytest.approx((6.35 + 273.05) / 2)


@pytest.mark.parametrize(
    ('n_pages', 'sides'),
    [(8, ['single', 'right', 'left', 'right', 'left', 'right', 'left', 'single'])],
)
def test_prodigi_pages_are_cover_then_right_left_then_back(n_pages: int, sides: list[str]) -> None:
    p = _catalogue().profile('prodigi_book')
    got = [g.book_page_side(p, i, n_pages) for i in range(1, n_pages + 1)]
    assert got == sides


def test_lulu_page_one_is_right_and_pages_alternate() -> None:
    p = _catalogue().profile('lulu_interior')
    assert [g.book_page_side(p, i, 6) for i in range(1, 7)] == [
        'right', 'left', 'right', 'left', 'right', 'left',
    ]  # fmt: skip


def test_an_office_book_has_no_sides() -> None:
    p = _catalogue().profile('office')
    assert {g.book_page_side(p, i, 5) for i in range(1, 6)} == {'single'}


def test_a_shop_book_without_a_side_rule_still_alternates_for_its_gutter() -> None:
    p = _catalogue().profile('shop_bleed')
    assert [g.book_page_side(p, i, 4) for i in range(1, 5)] == ['right', 'left', 'right', 'left']


def test_a_box_that_touches_a_trim_edge_grows_into_the_bleed_and_others_stay() -> None:
    p = _catalogue().profile('lulu_interior')
    a5 = _catalogue().page_size('a5_portrait')
    frame = g.page_frame(p, a5, 'single')
    b = 3.175
    assert frame.grow_into_bleed((0.0, 0.0, 148.0, 210.0)) == (-b, -b, 148.0 + b, 210.0 + b)
    assert frame.grow_into_bleed((0.0, 20.0, 74.0, 100.0)) == (-b, 20.0, 74.0, 100.0)
    assert frame.grow_into_bleed((20.0, 20.0, 80.0, 100.0)) == (20.0, 20.0, 80.0, 100.0)
    # a hundredth of a millimetre short of the edge is still the edge
    assert frame.grow_into_bleed((0.004, 20.0, 74.0, 100.0))[0] == -b


def test_without_bleed_nothing_grows() -> None:
    p = _catalogue().profile('prodigi_book')
    frame = g.page_frame(p, _catalogue().page_size('a5_portrait'), 'single')
    box = (0.0, 0.0, 148.0, 210.0)
    assert frame.grow_into_bleed(box) == box


def test_the_text_and_slot_types_are_frozen() -> None:
    slot = g.Slot(
        slot_id='s1', box_mm=(0, 0, 1, 1), photo_key=7, crop=(0, 0, 1, 1), fit='fill',
        locked=False, ppi=300.0, ppi_level='ok', ladder_px=600,
    )  # fmt: skip
    with pytest.raises(AttributeError):
        slot.ppi = 1.0  # type: ignore[misc]
