"""Prints, collage and contact sheet layouts (chapter 12, L-LO2)."""

from __future__ import annotations

import datetime as dt
import math
import random
from itertools import pairwise

import pytest

from src.domain import print_sheets as ps
from src.domain.date_words import day_words
from src.domain.framing import PhotoSubject
from src.domain.print_geometry import PPI_OK, Box, Page, inches, load_catalogue
from src.domain.print_layout import BookPhoto, load_templates
from src.domain.print_words import page_number_words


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
    assert page.frame.safe_box == (0.0, 0.0, page.frame.trim_w_mm, page.frame.trim_h_mm)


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


# --- collage --------------------------------------------------------------------------------

_MAX_CROP = 0.08


def _camera_mix(n: int, seed: int) -> list[BookPhoto]:
    """What a camera roll holds: mostly 3:2 and 4:3 landscape, some portrait, a few square."""
    rng = random.Random(seed)
    shapes = (
        [(6000, 4000)] * 6 + [(4000, 3000)] * 2 + [(4000, 6000)] * 2 + [(3000, 4000), (4000, 4000)]
    )
    return [_photo(i + 1, *rng.choice(shapes)) for i in range(n)]


def _live(page: Page) -> Box:
    return page.frame.safe_box


def _area(box: Box) -> float:
    return (box[2] - box[0]) * (box[3] - box[1])


SEEDS = range(40)


# in quarters: forty layouts in one test passed the unit budget on a loaded host
@pytest.mark.parametrize(
    'seeds', [SEEDS[i : i + 10] for i in range(0, len(SEEDS), 10)], ids=lambda s: f'seeds-{s.start}'
)
@pytest.mark.parametrize('page_size', [A4, A4_WIDE])
@pytest.mark.parametrize('n', [10, 13, 16, 17, 20, 33, 47, 60])
def test_a_collage_covers_at_least_nine_tenths_of_the_live_area(
    n: int, page_size, seeds: range
) -> None:
    for seed in seeds:
        out = ps.layout_collage(_camera_mix(n, seed * 100 + n), OFFICE, page_size)
        [page] = out.pages
        covered = sum(_area(s.box_mm) for s in page.slots) / _area(_live(page))
        assert covered == pytest.approx(out.coverage, abs=1e-3)
        assert out.coverage >= 0.9, (n, seed, out.coverage)


@pytest.mark.parametrize('page_size', [A4, A4_WIDE])
@pytest.mark.parametrize('n', [5, 6, 7, 8, 9])
def test_a_collage_of_five_to_nine_photos_reports_its_true_coverage_and_is_centred(
    n: int, page_size
) -> None:
    for seed in SEEDS:
        out = ps.layout_collage(_camera_mix(n, seed * 100 + n), OFFICE, page_size)
        [page] = out.pages
        live = _live(page)
        covered = sum(_area(s.box_mm) for s in page.slots) / _area(live)
        assert covered == pytest.approx(out.coverage, abs=1e-3), (n, seed)
        boxes = [s.box_mm for s in page.slots]
        left, right = min(b[0] for b in boxes), max(b[2] for b in boxes)
        top, bottom = min(b[1] for b in boxes), max(b[3] for b in boxes)
        assert (left + right) / 2 == pytest.approx((live[0] + live[2]) / 2, abs=0.05), (n, seed)
        assert (top + bottom) / 2 == pytest.approx((live[1] + live[3]) / 2, abs=0.05), (n, seed)


def test_every_collage_photo_keeps_its_order_and_lies_inside_the_live_area_without_overlap() -> (
    None
):
    photos = _mixed(30, 4)
    [page] = ps.layout_collage(photos, OFFICE, A4).pages
    assert [s.photo_key for s in page.slots] == [p.photo_key for p in photos]
    live = _live(page)
    boxes = [s.box_mm for s in page.slots]
    assert all(_contains(live, b, 0.02) for b in boxes)
    for i, a in enumerate(boxes):
        for b in boxes[i + 1 :]:
            overlap_w = min(a[2], b[2]) - max(a[0], b[0])
            overlap_h = min(a[3], b[3]) - max(a[1], b[1])
            assert overlap_w <= 0.02 or overlap_h <= 0.02


def test_no_collage_image_is_cropped_more_than_eight_percent_and_none_is_stretched() -> None:
    for n, seed in ((5, 1), (12, 2), (25, 3), (60, 4)):
        photos = _mixed(n, seed)
        [page] = ps.layout_collage(photos, OFFICE, A4).pages
        for slot, photo in zip(page.slots, photos, strict=True):
            w, h = slot.box_mm[2] - slot.box_mm[0], slot.box_mm[3] - slot.box_mm[1]
            box_aspect, photo_aspect = w / h, photo.subject.aspect
            thrown = 1.0 - min(box_aspect / photo_aspect, photo_aspect / box_aspect)
            assert thrown <= _MAX_CROP + 0.005, (n, slot.slot_id, thrown)
            c = slot.crop
            crop_aspect = (
                (c[2] - c[0]) * photo.subject.width / ((c[3] - c[1]) * photo.subject.height)
            )
            if slot.fit == 'fill':
                assert crop_aspect == pytest.approx(box_aspect, rel=_ASPECT_TOL)
            else:
                assert crop_aspect == pytest.approx(photo_aspect, rel=1e-6)


def test_a_collage_row_fills_the_live_width() -> None:
    [page] = ps.layout_collage(_mixed(24, 8), OFFICE, A4).pages
    live = _live(page)
    rows: dict[float, list[Box]] = {}
    for s in page.slots:
        rows.setdefault(round(s.box_mm[1], 1), []).append(s.box_mm)
    assert len(rows) >= 2
    for boxes in rows.values():
        assert min(b[0] for b in boxes) == pytest.approx(live[0], abs=0.02)
        assert max(b[2] for b in boxes) == pytest.approx(live[2], abs=0.02)


def test_a_collage_is_one_page_of_the_template_and_needs_a_collage_profile() -> None:
    out = ps.layout_collage(_mixed(8, 2), OFFICE, A4)
    assert [p.template_id for p in out.pages] == ['collage_page']
    assert out.pages[0].role == 'photos'
    with pytest.raises(ValueError, match='collage'):
        ps.layout_collage(_mixed(8, 2), _CATALOGUE.profile('prodigi_book'), A4)
    with pytest.raises(ValueError, match='photo'):
        ps.layout_collage([], OFFICE, A4)


def test_a_collage_on_a_shop_profile_stays_inside_the_safe_area() -> None:
    [page] = ps.layout_collage(_mixed(18, 3), SHOP, A4).pages
    assert page.frame.bleed_mm == SHOP.bleed_mm
    assert all(_contains(page.frame.safe_box, s.box_mm, 0.02) for s in page.slots)


def test_photos_no_page_can_tile_are_laid_out_whole_with_the_truthful_coverage() -> None:
    portraits = [_photo(i, 4000, 6000) for i in range(1, 6)]
    out = ps.layout_collage(portraits, OFFICE, A4_WIDE)
    [page] = out.pages
    assert out.coverage < 0.9
    live = _live(page)
    assert all(_contains(live, s.box_mm, 0.02) for s in page.slots)
    for s in page.slots:
        w, h = s.box_mm[2] - s.box_mm[0], s.box_mm[3] - s.box_mm[1]
        assert 1.0 - min((w / h) / (4 / 6), (4 / 6) / (w / h)) <= _MAX_CROP + 0.005


# --- contact sheet --------------------------------------------------------------------------


def _sheet(
    n: int,
    columns: int = 5,
    names: bool = True,
    dated: bool = True,
    page_size=A4,
):
    photos = _mixed(n, n)
    file_names = [f'IMG_{i:04d}.jpg' for i in range(n)] if names else None
    dates = [dt.date(2024, 1, 1) + dt.timedelta(days=i * 37) for i in range(n)] if dated else None
    return (
        photos,
        file_names,
        dates,
        ps.layout_contact_sheet(
            photos, OFFICE, page_size, columns, file_names, dates, title='Holiday 2024'
        ),
    )


def _rows_of(page: Page) -> int:
    return len({round(s.box_mm[1], 2) for s in page.slots})


@pytest.mark.parametrize('columns', [3, 5, 8])
@pytest.mark.parametrize('n', [1, 7, 23, 60, 101])
def test_a_contact_sheet_shows_every_photo_once_in_order_and_pages_by_ceil(
    n: int, columns: int
) -> None:
    photos, _names, _dates, out = _sheet(n, columns)
    first = out.pages[0]
    rows = max(len({round(s.box_mm[1], 2) for s in p.slots}) for p in out.pages)
    assert len(out.pages) == math.ceil(n / (columns * rows))
    keys = [s.photo_key for p in out.pages for s in p.slots]
    assert keys == [p.photo_key for p in photos]
    assert all(1 <= count <= columns for p in out.pages for count in _row_counts(p))
    assert first.role == 'sheet'
    assert {p.template_id for p in out.pages} == {'sheet_page'}


@pytest.mark.parametrize('columns', [3, 4, 6])
@pytest.mark.parametrize('extra', [1, 3, 9])
def test_the_last_two_sheets_share_the_photos_so_the_last_is_never_mostly_empty(
    columns: int, extra: int
) -> None:
    _p, _n, _d, full = _sheet(1000, columns)
    per_page = len(full.pages[0].slots)
    n = 2 * per_page + extra
    photos, _names, _dates, out = _sheet(n, columns)
    counts = [len(p.slots) for p in out.pages]
    assert counts[:-2] == [per_page]
    assert sum(counts) == n
    assert abs(counts[-1] - counts[-2]) <= 1
    assert counts[-1] >= per_page / 2
    assert [s.photo_key for p in out.pages for s in p.slots] == [p.photo_key for p in photos]


def _row_counts(page: Page) -> list[int]:
    ys = sorted({round(s.box_mm[1], 2) for s in page.slots})
    return [sum(1 for s in page.slots if round(s.box_mm[1], 2) == y) for y in ys]


@pytest.mark.parametrize('columns', [3, 4, 5, 6, 8])
@pytest.mark.parametrize('extra', [1, 2, 3, 5, 7, 11])
def test_a_page_that_is_not_full_has_full_rows_and_one_short_row_last(
    columns: int, extra: int
) -> None:
    _p, _n, _d, full = _sheet(1000, columns)
    per_page = len(full.pages[0].slots)
    _photos, _names, _dates, out = _sheet(2 * per_page + extra, columns)
    for page in out.pages:
        counts = _row_counts(page)
        assert len(counts) == math.ceil(len(page.slots) / columns), counts
        assert all(c == columns for c in counts[:-1]), counts
        assert counts[-1] == len(page.slots) - columns * (len(counts) - 1)


@pytest.mark.parametrize('columns', [4, 6])
def test_the_last_two_sheets_spread_their_rows_down_the_page_with_the_cells_unchanged(
    columns: int,
) -> None:
    """The last two sheets hold fewer rows than a full one; their rows are spread so the last row ends where a
    full sheet's does, instead of a blank quarter at the bottom (w20 vision: judged unbalanced)."""
    _p, _n, _d, full = _sheet(1000, columns)
    per_page = len(full.pages[0].slots)
    _photos, _names, _dates, out = _sheet(2 * per_page + 5, columns)
    for page in out.pages[:-2]:
        assert len(page.slots) == per_page
    grid = full.pages[0]
    for page in out.pages[-2:]:
        assert len(_row_counts(page)) < len(_row_counts(grid))
        assert min(s.box_mm[1] for s in page.slots) == pytest.approx(
            min(s.box_mm[1] for s in grid.slots), abs=0.05
        )
        assert max(s.box_mm[3] for s in page.slots) == pytest.approx(
            max(s.box_mm[3] for s in grid.slots), abs=0.05
        )
        for slot, place in zip(page.slots, grid.slots, strict=False):
            assert slot.box_mm[0::2] == pytest.approx(place.box_mm[0::2], abs=0.05)
            assert slot.box_mm[3] - slot.box_mm[1] == pytest.approx(
                place.box_mm[3] - place.box_mm[1], abs=0.05
            )
        ys = sorted({round(s.box_mm[1], 2) for s in page.slots})
        pitches = [b - a for a, b in pairwise(ys)]
        assert max(pitches) - min(pitches) < 0.05  # even spacing


def test_a_single_sheet_is_top_aligned_in_the_grid_whatever_its_count() -> None:
    _p, _n, _d, full = _sheet(1000, 4)
    _photos, _names, _dates, out = _sheet(6, 4)
    assert len(out.pages) == 1
    for slot, place in zip(out.pages[0].slots, full.pages[0].slots, strict=False):
        assert slot.box_mm == pytest.approx(place.box_mm, abs=0.05)


def test_each_photo_is_whole_in_its_cell_and_the_cells_are_equal() -> None:
    _p, _n, _d, out = _sheet(40, 4)
    widths = [s.box_mm[2] - s.box_mm[0] for p in out.pages for s in p.slots]
    heights = [s.box_mm[3] - s.box_mm[1] for p in out.pages for s in p.slots]
    assert max(widths) - min(widths) <= 0.02
    assert max(heights) - min(heights) <= 0.02
    for p in out.pages:
        for s in p.slots:
            assert s.fit == 'whole'
            assert s.crop == (0.0, 0.0, 1.0, 1.0)
            assert _contains(p.frame.safe_box, s.box_mm, 0.02)


def test_the_file_name_and_date_are_under_their_photo() -> None:
    _photos, names, dates, out = _sheet(14, 4)
    assert names is not None
    assert dates is not None
    index = 0
    for page in out.pages:
        for slot in page.slots:
            under = [
                t
                for t in page.texts
                if t.role in ('file_name', 'date')
                and slot.box_mm[0] - 0.02 <= t.box_mm[0] <= slot.box_mm[2]
                and t.box_mm[1] >= slot.box_mm[3] - 0.02
                and t.box_mm[1] - slot.box_mm[3] < 12
            ]
            by_role = {t.role: t for t in under}
            assert by_role['file_name'].text == names[index]
            assert by_role['date'].text == day_words(dates[index])
            assert by_role['file_name'].box_mm[3] <= by_role['date'].box_mm[1] + 0.02
            assert all(_contains(page.frame.safe_box, t.box_mm, 0.02) for t in under)
            index += 1
    assert index == 14


def test_a_sheet_without_names_or_dates_has_those_texts_left_out() -> None:
    _p, _n, _d, no_names = _sheet(9, 3, names=False)
    roles = {t.role for p in no_names.pages for t in p.texts}
    assert 'file_name' not in roles
    assert 'date' in roles
    _p, _n, _d, bare = _sheet(9, 3, names=False, dated=False)
    assert {t.role for p in bare.pages for t in p.texts} == {'title', 'page_number'}


def test_a_missing_name_or_date_of_one_photo_leaves_only_its_own_text_out() -> None:
    photos = _mixed(3, 1)
    out = ps.layout_contact_sheet(
        photos,
        OFFICE,
        A4,
        3,
        ['a.jpg', None, 'c.jpg'],
        [None, dt.date(2020, 2, 3), None],
        title='T',
    )
    texts = [(t.role, t.text) for t in out.pages[0].texts if t.role in ('file_name', 'date')]
    assert texts == [('file_name', 'a.jpg'), ('date', 'February 3, 2020'), ('file_name', 'c.jpg')]


def test_the_header_has_the_title_and_the_page_number_of_every_page() -> None:
    _p, _n, _d, out = _sheet(90, 3)
    total = len(out.pages)
    assert total >= 2
    for number, page in enumerate(out.pages, start=1):
        header = {t.role: t for t in page.texts if t.role in ('title', 'page_number')}
        assert header['title'].text == 'Holiday 2024'
        assert header['page_number'].text == page_number_words(number, total)
        top_slot = min(s.box_mm[1] for s in page.slots)
        assert all(t.box_mm[3] <= top_slot for t in header.values())


def test_a_long_file_name_is_shortened_to_its_cell() -> None:
    out = ps.layout_contact_sheet(
        _mixed(2, 1), OFFICE, A4, 8, ['n' * 90, 'short.jpg'], None, title='T'
    )
    long_name = next(t for t in out.pages[0].texts if t.role == 'file_name')
    assert len(long_name.text) == long_name.max_chars < 90
    assert long_name.text.endswith('…')


def test_the_sheet_refuses_what_it_cannot_lay_out() -> None:
    photos = _mixed(4, 1)
    for columns in (2, 9):
        with pytest.raises(ValueError, match='columns'):
            ps.layout_contact_sheet(photos, OFFICE, A4, columns, None, None, title='T')
    with pytest.raises(ValueError, match='file names'):
        ps.layout_contact_sheet(photos, OFFICE, A4, 4, ['a'], None, title='T')
    with pytest.raises(ValueError, match='dates'):
        ps.layout_contact_sheet(photos, OFFICE, A4, 4, None, [None], title='T')
    with pytest.raises(ValueError, match='photo'):
        ps.layout_contact_sheet([], OFFICE, A4, 4, None, None, title='T')
    with pytest.raises(ValueError, match='contact sheet'):
        ps.layout_contact_sheet(
            photos, _CATALOGUE.profile('prodigi_book'), A4, 4, None, None, title='T'
        )


def test_the_collage_and_sheet_templates_are_data() -> None:
    ids = {t.template_id for t in load_templates()}
    assert {'prints_one', 'collage_page', 'sheet_page'} <= ids


def test_a_collage_crop_keeps_a_person_the_detector_found_without_a_face_box() -> None:
    # the collage closes its last gap by cropping at most 8 percent; with a face on the left and a
    # masked man on the right edge the crop must go off the left side, not through the man
    man = (0.8, 0.2, 0.97, 0.95)
    photo = BookPhoto(1, PhotoSubject(6000, 4000, faces=((0.25, 0.3, 0.3, 0.4),), persons=(man,)))
    page = ps.layout_collage([photo], OFFICE, A4).pages[0]
    [slot] = page.slots
    assert slot.fit == 'fill'
    assert slot.crop[0] <= man[0]
    assert man[2] <= slot.crop[2]
