"""The print outputs' evaluation kit (``scripts/bench/library_eval_prints.py``): its pre-registered bars, its
preparation and every row against a fake API (lane EK12)."""

from __future__ import annotations

import calendar
import io
import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from PIL import Image, ImageCms
from test_print_rules import Plan, build

from scripts.bench import (
    _print_eval_geometry as geo,
    _print_eval_kit as kit_mod,
    _print_eval_rows_book as rows_book,
    _print_eval_rows_calendar as rows_calendar,
    _print_eval_rows_eligibility as rows_eligibility,
    _print_eval_rows_files as rows_files,
    _print_eval_rows_layout as rows_layout,
    _print_eval_vision as vision,
    _print_rules as pr,
    library_eval_prints as kit,
)
from scripts.bench._eval_api import EXIT_PRECONDITION, exit_code
from tests._fake_args import fake_as
from tests.scripts.prints_eval_fakes import (
    BOOK_SHOP,
    PRINTS_LIST_MAX,
    PROFILE,
    SHOP,
    FakePrints,
    _by,
    _by_bar,
    _calendar_kit,
    _cut,
    _kit,
    _made,
    _original,
    needs_font,
)


# ------------------------------------------------------------------ the bars, fixed before any row runs


def test_every_bar_is_registered_once_and_frozen() -> None:
    assert len(kit_mod.BARS) == len(kit_mod._BARS)
    with pytest.raises(TypeError):
        fake_as(dict, kit_mod.BARS)['x'] = None


def test_the_chapters_bars_are_the_registered_ones() -> None:
    bars = kit_mod.BARS
    faces = bars['faces_cut']
    assert (faces.point, faces.bound, faces.side, faces.min_photos) == (0.0, 0.01, 'upper', 300)
    good = bars['vision_pages_good']
    assert (good.point, good.side) == (0.90, 'lower')
    for name in (
        'book_pdf_rules',
        'resolution_mismatch',
        'calendar_grid',
        'prints_tags',
        'sheets_contact',
    ):
        assert (bars[name].point, bars[name].side) == (0.0, 'upper')


def test_a_zero_bar_passes_on_zero_and_fails_on_one() -> None:
    assert kit_mod.verdict('book_pdf_rules', 0, 3)['verdict'] == 'pass'
    assert kit_mod.verdict('book_pdf_rules', 1, 3)['verdict'] == 'fail'
    assert kit_mod.verdict('book_pdf_rules', 0, 2)['verdict'] == 'too_few'


def test_a_not_measured_row_does_not_fail_the_run() -> None:
    assert exit_code([kit_mod.not_measured('book_disk_ladder_left', 'no --derived-root')]) == 0


# ------------------------------------------------------------------ small helpers


def test_a_text_cut_to_its_box_still_matches_its_source() -> None:
    assert kit_mod.text_matches('Summer in Lisbon', 'Summer in Lisbon')
    assert kit_mod.text_matches('Summer in Lis…', 'Summer in Lisbon')
    assert not kit_mod.text_matches('Winter in Lis…', 'Summer in Lisbon')
    assert not kit_mod.text_matches('Summer', 'Summer in Lisbon')


def test_the_page_range_follows_min_max_and_step() -> None:
    profile = {'min_pages': 24, 'max_pages': 100, 'page_step': 2}
    assert kit_mod.in_page_range(24, profile)
    assert kit_mod.in_page_range(100, profile)
    assert not kit_mod.in_page_range(25, profile)
    assert not kit_mod.in_page_range(22, profile)
    assert not kit_mod.in_page_range(102, profile)


@pytest.mark.parametrize(
    ('body', 'code'),
    [
        ({'code': 'print_too_few_photos'}, 'print_too_few_photos'),
        ({'detail': {'code': 'print_stale_slots', 'pages': ['a']}}, 'print_stale_slots'),
        ({'detail': 'print_too_large: more than 1,000 pages'}, 'print_too_large'),
        ({'detail': 'nothing'}, ''),
    ],
)
def test_an_error_code_is_read_from_the_body(body: dict[str, Any], code: str) -> None:
    assert kit_mod.error_code(httpx.Response(422, json=body)) == code


def test_the_disk_check_finds_a_ladder_crop_left_and_an_earlier_crop_changed(
    tmp_path: Path,
) -> None:
    from src.domain.derived_keys import variant

    root = tmp_path / 'derived'
    root.mkdir()
    (root / f'{"a" * 16}_{variant(0.0, 0, 2151)}.jpg').write_bytes(b'slideshow')
    before = kit_mod.derived_listing(root)
    ladder = root / f'{"b" * 16}_{variant(0.0, 0, 3000)}.jpg'
    ladder.write_bytes(b'print crop')
    assert kit_mod.disk_findings(before, kit_mod.derived_listing(root)) == ([ladder.name], [])
    ladder.unlink()
    assert kit_mod.disk_findings(before, kit_mod.derived_listing(root)) == ([], [])
    (root / f'{"a" * 16}_{variant(0.0, 0, 2151)}.jpg').write_bytes(b'changed slideshow')
    assert kit_mod.disk_findings(before, kit_mod.derived_listing(root))[1] != []


def test_a_slideshow_size_is_not_a_rung_of_the_ladder() -> None:
    assert 2151 not in kit_mod.PRINT_LADDER
    assert len(kit_mod.ladder_variants()) == len(kit_mod.PRINT_LADDER)


def test_a_chapter_titled_as_the_book_is_shown_by_the_title_page_alone() -> None:
    """A one-day memory: its only chapter carries the book's title, and the layout shows it once, on the title page."""

    def page(role: str, *texts: str) -> dict[str, Any]:
        return {'role': role, 'texts': [{'text': t} for t in texts]}

    one_day = {'pages': [page('title', 'April 27, 2021'), page('photos')]}
    assert rows_book.titles_present(one_day, 'April 27, 2021', ['April 27, 2021'])
    assert not rows_book.titles_present(one_day, 'April 27, 2021', ['April 27, 2021', 'Evening'])
    two_days = {
        'pages': [
            page('title', 'A weekend'),
            page('chapter', 'Saturday'),
            page('chapter', 'Sunday'),
        ]
    }
    assert rows_book.titles_present(two_days, 'A weekend', ['Saturday', 'Sunday'])
    assert not rows_book.titles_present(two_days, 'A weekend', ['Saturday', 'Monday'])


def test_ordered_photos_are_a_subsequence_of_the_source() -> None:
    assert rows_book.in_order(['b', 'd'], ['a', 'b', 'c', 'd'])
    assert not rows_book.in_order(['d', 'b'], ['a', 'b', 'c', 'd'])
    assert not rows_book.in_order(['x'], ['a'])


# ------------------------------------------------------------------ the row book


@needs_font
def test_a_good_book_has_no_finding_on_any_book_bar(tmp_path: Path) -> None:
    k, _api = _kit(tmp_path)
    rows = rows_book.row_book(k)
    assert [r['k'] for r in rows[:3]] == [0, 0, 0]
    # one memory in the fake: the registered bars need three before they judge
    assert _by_bar(rows)['book_pdf_rules'] == 'too_few'


@needs_font
@pytest.mark.parametrize(
    ('faults', 'bar'),
    [
        ({'pdf': {'embed_font': False}}, 'book_pdf_rules'),
        ({'pdf': {'standard': 'pdf_plain'}}, 'book_pdf_rules'),
        ({'drop_chapter': 'Belem'}, 'book_titles'),
        ({'title': 'Another title'}, 'book_titles'),
    ],
)
def test_a_planted_fault_is_counted_by_its_bar(
    tmp_path: Path, faults: dict[str, Any], bar: str
) -> None:
    k, _api = _kit(tmp_path, **faults)
    row = next(r for r in rows_book.row_book(k) if r['bar'] == bar)
    assert row['k'] == 1


@needs_font
def test_a_book_outside_the_profiles_page_range_is_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    k, _api = _kit(tmp_path)
    monkeypatch.setitem(PROFILE, 'min_pages', 6)
    row = next(r for r in rows_book.row_book(k) if r['bar'] == 'book_page_range')
    assert row['k'] == 1


@needs_font
def test_the_disk_bars_are_not_measured_without_a_derived_root(tmp_path: Path) -> None:
    k, _api = _kit(tmp_path)
    rows = {r['bar']: r for r in rows_book.row_book(k)}
    assert rows['book_disk_ladder_left']['verdict'] == 'not_measured'


@needs_font
def test_a_ladder_crop_left_after_the_export_fails_the_disk_bar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.domain.derived_keys import variant

    derived = tmp_path / 'derived'
    derived.mkdir()
    k, api = _kit(tmp_path)
    k.derived = derived
    original = api.create

    def create_and_leave_a_crop(body: dict[str, Any]) -> dict[str, str]:
        (derived / f'{"c" * 16}_{variant(0.0, 0, 3000)}.jpg').write_bytes(b'left behind')
        return original(body)

    monkeypatch.setattr(api, 'create', create_and_leave_a_crop)
    rows = {r['bar']: r for r in rows_book.row_book(k)}
    assert rows['book_disk_ladder_left']['k'] == 1
    assert rows['book_disk_earlier_changed']['k'] == 0


@needs_font
def test_every_exported_book_is_recorded_for_the_rows_that_read_outputs(tmp_path: Path) -> None:
    k, _api = _kit(tmp_path)
    rows_book.row_book(k)
    [case] = k.cases.all()
    assert (case.row, case.kind, case.media) == ('book', 'book', 'pdf')
    assert Path(case.file).is_file()


# ------------------------------------------------------------------ the row book_sources


@needs_font
def test_books_from_an_album_a_range_and_a_selection_pass(tmp_path: Path) -> None:
    k, _api = _kit(tmp_path, profiles=[PROFILE, BOOK_SHOP])
    result = {r['bar']: r for r in rows_book.row_book_sources(k)}
    assert [
        result[b]['k']
        for b in ('sources_pdf_rules', 'sources_near_copies', 'sources_order', 'sources_too_few')
    ] == [0, 0, 0, 0]
    assert result['sources_pdf_rules']['verdict'] == 'pass'


@needs_font
def test_a_book_out_of_the_sources_order_is_counted(tmp_path: Path) -> None:
    k, _api = _kit(tmp_path, shuffle=True)
    row = next(r for r in rows_book.row_book_sources(k) if r['bar'] == 'sources_order')
    assert row['k'] == 3


@needs_font
def test_two_photos_of_one_near_copy_stack_in_a_book_are_counted(tmp_path: Path) -> None:
    stack = {
        'near_dup_group_id': 'g1',
        'capture': {'taken_local': '2025-01-01T10:00:00'},
        'width': 1,
        'height': 1,
        'faces': [],
    }
    k, _api = _kit(tmp_path, photos={'img299': stack, 'img298': dict(stack)})
    row = next(r for r in rows_book.row_book_sources(k) if r['bar'] == 'sources_near_copies')
    assert row['k'] >= 1


@needs_font
def test_a_source_below_the_minimum_is_refused_with_its_code_and_no_document(
    tmp_path: Path,
) -> None:
    k, api = _kit(tmp_path, profiles=[PROFILE, BOOK_SHOP])
    assert rows_book.too_few_refused(k, k.album()[1])
    assert len(api.documents) == 0


@needs_font
def test_a_too_small_source_that_is_accepted_fails_the_refusal_bar(tmp_path: Path) -> None:
    k, _api = _kit(tmp_path, profiles=[PROFILE, BOOK_SHOP], accept_too_few=True)
    row = next(r for r in rows_book.row_book_sources(k) if r['bar'] == 'sources_too_few')
    assert row['k'] == 1


@needs_font
def test_a_refusal_with_another_code_does_not_count_as_the_too_few_refusal(tmp_path: Path) -> None:
    k, _api = _kit(tmp_path, profiles=[PROFILE, BOOK_SHOP], code='print_source_empty')
    assert not rows_book.too_few_refused(k, k.album()[1])


# ------------------------------------------------------------------ the faces on a page


def _geo_page(**over: Any) -> dict[str, Any]:
    page: dict[str, Any] = {
        'trim_mm': [210.0, 216.0],
        'bleed_mm': 3.0,
        'safe_mm': 10.0,
        'gutter_mm': 6.0,
        'side': 'single',
        'texts': [],
    }
    page.update(over)
    return page


def _slot(box: list[float], crop: list[float] | None = None, fit: str = 'fill') -> dict[str, Any]:
    return {'box_mm': box, 'crop': crop or [0.0, 0.0, 1.0, 1.0], 'fit': fit}


# a face that, grown for hair (0.4 of its height up) and 0.2 of its width to each side, stays well inside
FACE = [0.45, 0.45, 0.55, 0.6]
SLOT = [20.0, 20.0, 190.0, 190.0]


def test_a_face_in_the_middle_of_a_slot_is_not_cut() -> None:
    assert geo.cut_reasons(FACE, _slot(SLOT), _geo_page(), 1.0) == []


def test_the_face_is_grown_before_it_is_tested() -> None:
    # the stored box is inside the crop (it starts at 0.32 of a crop that starts at 0.3), its grown box is not
    crop = [0.0, 0.3, 1.0, 1.0]
    near_top = [0.45, 0.32, 0.55, 0.42]
    assert geo.cut_reasons(near_top, _slot(SLOT, crop), _geo_page(), 1.0) == ['slot_edge']
    lower = [0.45, 0.45, 0.55, 0.55]
    assert geo.cut_reasons(lower, _slot(SLOT, crop), _geo_page(), 1.0) == []


def test_a_face_outside_the_crop_is_cut_by_the_slot_edge() -> None:
    crop = [0.0, 0.0, 0.5, 1.0]  # the face straddles the crop's right edge
    small = [20.0, 20.0, 100.0, 100.0]
    assert geo.cut_reasons(FACE, _slot(small, crop), _geo_page(), 1.0) == ['slot_edge']


def test_a_face_partly_cropped_off_is_still_cut() -> None:
    slot = _slot([20.0, 20.0, 100.0, 100.0], [0.0, 0.0, 0.5, 1.0])
    assert geo.cut_reasons(FACE, slot, _geo_page(), 1.0) == ['slot_edge']
    assert not geo.dropped_at_edge(FACE, slot, _geo_page(), 1.0)


def test_a_face_cropped_out_at_the_originals_edge_is_not_cut_but_counted_dropped() -> None:
    crop = [0.0, 0.05, 0.947, 1.0]
    face = [0.963, 0.202, 1.0, 0.264]
    assert geo.cut_reasons(face, _slot(SLOT, crop), _geo_page(), 1.0) == []
    assert geo.dropped_at_edge(face, _slot(SLOT, crop), _geo_page(), 1.0)


def test_a_face_cropped_out_in_the_middle_of_the_photo_is_a_dropped_cut() -> None:
    crop = [0.0, 0.0, 0.5, 1.0]
    face = [0.7, 0.45, 0.8, 0.6]
    assert geo.cut_reasons(face, _slot(SLOT, crop), _geo_page(), 1.0) == ['dropped']
    assert not geo.dropped_at_edge(face, _slot(SLOT, crop), _geo_page(), 1.0)


def test_a_face_in_the_bleed_is_cut() -> None:
    slot = _slot([-3.0, -3.0, 213.0, 100.0])  # a full-bleed slot: its top 3 mm are trimmed away
    face = [0.45, 0.0, 0.55, 0.05]
    assert 'bleed' in geo.cut_reasons(face, slot, _geo_page(), 1.0)


def test_a_face_under_the_gutter_is_cut_on_the_inner_side_only() -> None:
    slot = _slot([100.0, 20.0, 210.0, 120.0])
    face = [
        0.9,
        0.4,
        0.98,
        0.6,
    ]  # the right edge of the slot, past the gutter band of a left page (from 204 mm)
    assert 'gutter' in geo.cut_reasons(face, slot, _geo_page(side='left'), 1.0)
    assert 'gutter' not in geo.cut_reasons(face, slot, _geo_page(side='right'), 1.0)


def test_a_face_outside_the_safe_area_but_inside_the_page_is_cut() -> None:
    slot = _slot([0.0, 0.0, 210.0, 216.0])
    face = [0.45, 0.4, 0.55, 0.5]
    assert geo.cut_reasons(face, slot, _geo_page(), 1.0) == []
    near_edge = [0.01, 0.4, 0.05, 0.5]
    assert geo.cut_reasons(near_edge, slot, _geo_page(), 1.0) == ['safe_area']


def test_a_text_box_over_a_face_cuts_it_and_an_empty_text_does_not() -> None:
    placed = geo.placed_face(FACE, _slot(SLOT), 1.0)
    box = [placed[0], placed[1], placed[2], placed[3]]
    assert geo.cut_reasons(
        FACE, _slot(SLOT), _geo_page(texts=[{'box_mm': box, 'text': 'Lisbon'}]), 1.0
    ) == ['text']
    assert (
        geo.cut_reasons(FACE, _slot(SLOT), _geo_page(texts=[{'box_mm': box, 'text': ''}]), 1.0)
        == []
    )


def test_a_photo_set_whole_places_its_face_by_the_photo_not_the_crop() -> None:
    slot = _slot(
        [20.0, 20.0, 190.0, 100.0], fit='whole'
    )  # a wide box, a square photo: 80 mm square, centred
    placed = geo.placed_face(FACE, slot, 1.0)
    assert placed[0] == pytest.approx(20.0 + (170.0 - 80.0) / 2 + 0.43 * 80.0)
    assert placed[3] == pytest.approx(20.0 + 0.6 * 80.0)
    assert geo.cut_reasons(FACE, slot, _geo_page(), 1.0) == []


# ------------------------------------------------------------------ the rows faces, resolution and profiles


@needs_font
def test_faces_placed_clear_of_every_edge_are_not_cut(tmp_path: Path) -> None:
    k, _api = _made(tmp_path, faces=True)
    [row] = rows_layout.row_faces(k)
    assert (row['k'], row['n']) == (0, 18)


@needs_font
def test_a_face_the_crop_cuts_is_counted_once_per_placement(tmp_path: Path) -> None:
    k, _api = _made(tmp_path, faces=True, crops={'img299': [0.0, 0.0, 0.5, 1.0]})
    [row] = rows_layout.row_faces(k)
    assert row['k'] == 1


def test_the_rows_that_read_outputs_stop_without_any(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    k, _api = _kit(tmp_path)
    with pytest.raises(SystemExit) as stop:
        rows_layout.row_faces(k)
    assert stop.value.code == EXIT_PRECONDITION
    assert 'no outputs recorded' in capsys.readouterr().err


@needs_font
def test_a_served_ppi_that_the_pdf_confirms_passes(tmp_path: Path) -> None:
    k, _api = _made(tmp_path)
    rows = {r['bar']: r for r in rows_layout.row_resolution(k)}
    assert [
        rows[b]['k'] for b in ('resolution_mismatch', 'resolution_enlarged', 'resolution_unlisted')
    ] == [0, 0, 0]
    assert rows['resolution_mismatch']['n'] == 18


@needs_font
def test_a_served_ppi_the_pdf_does_not_hold_is_counted(tmp_path: Path) -> None:
    k, _api = _made(tmp_path, served_ppi=150.0)
    row = next(r for r in rows_layout.row_resolution(k) if r['bar'] == 'resolution_mismatch')
    assert row['k'] == 18


@needs_font
def test_an_image_with_more_pixels_than_its_crop_is_enlarged(tmp_path: Path) -> None:
    k, _api = _made(tmp_path, photo_size=(300, 150))  # the PDF's 600 x 300 px image
    row = next(r for r in rows_layout.row_resolution(k) if r['bar'] == 'resolution_enlarged')
    assert row['k'] == 18


@needs_font
def test_a_low_slot_missing_from_the_export_warnings_is_counted(tmp_path: Path) -> None:
    k, _api = _made(tmp_path, level='low')
    row = next(r for r in rows_layout.row_resolution(k) if r['bar'] == 'resolution_unlisted')
    assert row['k'] == 18
    k2, _api2 = _made(tmp_path / 'listed', level='low', warn_all=True)
    row2 = next(r for r in rows_layout.row_resolution(k2) if r['bar'] == 'resolution_unlisted')
    assert row2['k'] == 0


@needs_font
def test_a_pdf_with_another_image_count_than_the_document_fails_every_slot(tmp_path: Path) -> None:
    k, api = _made(tmp_path)
    api.documents['doc0']['pages'] = api.documents['doc0']['pages'][:-1]
    row = next(r for r in rows_layout.row_resolution(k) if r['bar'] == 'resolution_mismatch')
    assert row['k'] >= 5


def test_the_pixels_of_a_crop_are_the_photos_times_its_fraction() -> None:
    photo = {'width': 4000, 'height': 3000}
    assert rows_layout.crop_pixels(photo, {'crop': [0.0, 0.0, 0.5, 1.0]}) == (2000.0, 3000.0)


def test_page_boxes_are_compared_to_the_profiles_size_and_bleed_in_mm() -> None:
    size = {'width_mm': 100.0, 'height_mm': 150.0}
    good = {
        'media': (0.0, 0.0, 103.0, 153.0),
        'trim': (1.5, 1.5, 101.5, 151.5),
        'bleed': (0.0, 0.0, 103.0, 153.0),
    }
    assert not rows_layout.boxes_differ(good, size, 1.5)
    assert rows_layout.boxes_differ(good, {'width_mm': 100.5, 'height_mm': 150.0}, 1.5)
    assert rows_layout.boxes_differ(good, size, 3.0)
    assert not rows_layout.boxes_differ(
        {
            'media': (0.0, 0.0, 100.0, 150.0),
            'trim': (0.0, 0.0, 100.0, 150.0),
            'bleed': (0.0, 0.0, 100.0, 150.0),
        },
        size,
        0.0,
    )


@needs_font
def test_every_served_profile_gets_a_book_with_the_boxes_and_structure_it_asks(
    tmp_path: Path,
) -> None:
    k, _api = _kit(tmp_path, profiles=[PROFILE, SHOP])
    rows = {r['bar']: r for r in rows_layout.row_profiles(k)}
    assert (rows['profiles_boxes']['k'], rows['profiles_boxes']['n']) == (0, 2)
    assert rows['profiles_structure']['k'] == 0


@needs_font
@pytest.mark.parametrize(
    ('faults', 'bar'),
    [
        ({'size_off': 2.0}, 'profiles_boxes'),
        ({'no_covers': True}, 'profiles_structure'),
        ({'bad_sides': True}, 'profiles_structure'),
        ({'text_in_gutter': True}, 'profiles_structure'),
    ],
)
def test_a_profile_fault_is_counted_by_its_bar(
    tmp_path: Path, faults: dict[str, Any], bar: str
) -> None:
    k, _api = _kit(tmp_path, profiles=[PROFILE, SHOP], **faults)
    row = next(r for r in rows_layout.row_profiles(k) if r['bar'] == bar)
    assert row['k'] >= 1


def test_the_boxes_of_a_pdf_are_read_in_millimetres(tmp_path: Path) -> None:
    [boxes] = pr.page_boxes_mm(build(tmp_path))
    assert boxes['media'][2] == pytest.approx(216 * 25.4 / 72)
    assert boxes['trim'][0] == pytest.approx(3 * 25.4 / 72)


# ------------------------------------------------------------------ the row calendar


def test_the_reference_grid_is_the_standard_librarys_padded_to_six_rows() -> None:
    grid = rows_calendar.reference_grid(2028, 2, calendar.MONDAY)  # a leap February
    assert len(grid) == 6
    assert 29 in [d for week in grid for d in week]
    assert (
        rows_calendar.reference_grid(2027, 2, calendar.SUNDAY)[0]
        != rows_calendar.reference_grid(2027, 2, calendar.MONDAY)[0]
    )


def test_a_29_february_birthday_is_accepted_on_the_28th_or_the_1st_in_a_common_year() -> None:
    assert rows_calendar.birthday_cells(2, 29, 2028) == [(2, 29)]
    assert rows_calendar.birthday_cells(2, 29, 2027) == [(2, 28), (3, 1)]
    assert rows_calendar.birthday_cells(7, 4, 2027) == [(7, 4)]
    marks = {(2027, 2): {28: ['Anna']}, (2027, 3): {}}
    assert rows_calendar.birthday_on_page('Anna', 2, 29, 2027, marks)
    assert not rows_calendar.birthday_on_page('Boris', 2, 29, 2027, marks)
    assert rows_calendar.birthday_on_page('Anna', 7, 4, 2027, marks) is None


@needs_font
def test_calendars_that_follow_the_standard_librarys_grids_pass(tmp_path: Path) -> None:
    k, _api = _calendar_kit(tmp_path)
    rows = _by(rows_calendar.row_calendar(k))
    assert {name: rows[name]['k'] for name in rows} == {
        'calendar_grid': 0, 'calendar_holidays': 0, 'calendar_birthdays': 0, 'calendar_month_photo': 0,
    }  # fmt: skip
    assert (
        rows['calendar_grid']['n'] == 192
    )  # 2 countries x 2 years x 2 week starts x birthdays on and off x 12
    assert rows['calendar_birthdays']['n'] > 5


@needs_font
@pytest.mark.parametrize(
    ('fault', 'bar'),
    [
        ('grid_off', 'calendar_grid'),
        ('no_holidays', 'calendar_holidays'),
        ('no_birthdays', 'calendar_birthdays'),
        ('birthdays_when_off', 'calendar_birthdays'),
        ('wrong_month_photo', 'calendar_month_photo'),
    ],
)
def test_a_planted_calendar_fault_is_counted_by_its_bar(
    tmp_path: Path, fault: str, bar: str
) -> None:
    k, _api = _calendar_kit(tmp_path, **{fault: True})
    assert _by(rows_calendar.row_calendar(k))[bar]['k'] > 0


@needs_font
def test_the_librarys_holiday_country_is_put_back_and_one_calendar_is_recorded(
    tmp_path: Path,
) -> None:
    k, api = _calendar_kit(tmp_path)
    rows_calendar.row_calendar(k)
    assert api.country == 'PT'
    assert [c.row for c in k.cases.all()] == ['calendar']
    assert k.plan['year'] == 2025


# ------------------------------------------------------------------ the row eligibility


@needs_font
def test_a_person_excluded_after_the_book_is_served_stale_refused_410_and_gone_after_the_relayout(
    tmp_path: Path,
) -> None:
    k, _api = _kit(tmp_path)
    rows = _by(rows_eligibility.row_eligibility(k))
    assert {name: rows[name]['k'] for name in rows} == {
        'eligibility_not_stale': 0, 'eligibility_export_refused': 0, 'eligibility_file_gone': 0, 'eligibility_after_relayout': 0,
    }  # fmt: skip
    assert rows['eligibility_not_stale']['n'] == 24


@needs_font
@pytest.mark.parametrize(
    ('fault', 'bar'),
    [
        ('no_stale', 'eligibility_not_stale'),
        ('export_goes_through', 'eligibility_export_refused'),
        ('file_served', 'eligibility_file_gone'),
        ('relayout_keeps', 'eligibility_after_relayout'),
    ],
)
def test_a_planted_eligibility_fault_is_counted_by_its_bar(
    tmp_path: Path, fault: str, bar: str
) -> None:
    k, _api = _kit(tmp_path, **{fault: True})
    assert _by(rows_eligibility.row_eligibility(k))[bar]['k'] > 0


@needs_font
def test_the_book_is_made_from_the_memory_that_holds_the_planted_person_not_a_large_one(
    tmp_path: Path,
) -> None:
    k, api = _kit(tmp_path, decoys=4)  # four memories of 40 photos with no one in them: m1 has 24
    rows = _by(rows_eligibility.row_eligibility(k))
    assert {name: rows[name]['k'] for name in rows}['eligibility_not_stale'] == 0
    assert api.created == [{'memory_id': 'm1'}]


@needs_font
def test_an_earlier_file_the_exclusions_sweep_already_took_counts_as_gone(tmp_path: Path) -> None:
    """The exclusion's sweep (the row waits for it) may take the stale file first: 410 swept serves nothing too."""
    k, _api = _kit(tmp_path, file_swept=True)
    assert _by(rows_eligibility.row_eligibility(k))['eligibility_file_gone']['k'] == 0


@needs_font
def test_a_memory_with_a_few_photos_of_one_person_is_enough_for_the_eligibility_row(
    tmp_path: Path,
) -> None:
    """A memory curates a few photos and spreads its people: 3 of one person make the stale slots the bar reads."""
    k, api = _kit(tmp_path)
    for i in range(3, 24):
        api.photos[f'img{i}']['faces'] = []
    rows = _by(rows_eligibility.row_eligibility(k))
    assert {name: rows[name]['k'] for name in rows}['eligibility_not_stale'] == 0
    assert rows['eligibility_not_stale']['n'] == 3


@needs_font
def test_a_library_without_the_planted_person_stops_the_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    k, api = _kit(tmp_path)
    for photo in api.photos.values():
        photo['faces'] = []
    with pytest.raises(SystemExit) as stop:
        rows_eligibility.row_eligibility(k)
    assert stop.value.code == EXIT_PRECONDITION
    assert 'planted set is missing' in capsys.readouterr().err


# ------------------------------------------------------------------ the rows prints and sheets


GOOD_TAGS = {
    'JFIF:XResolution': 300, 'JFIF:YResolution': 300, 'JFIF:ResolutionUnit': 1,
    'ICC_Profile:ProfileDescription': 'sRGB IEC61966-2.1', 'File:FileName': 'x.jpg',
}  # fmt: skip


def _tags_of(extra: dict[str, Any] | None = None, drop: str | None = None) -> dict[str, Any]:
    tags = {**GOOD_TAGS, **(extra or {})}
    tags.pop(drop or '', None)
    return tags


def test_good_print_tags_have_no_fault() -> None:
    assert rows_files.tag_faults(_tags_of()) == []


@pytest.mark.parametrize(
    ('tags', 'fault'),
    [
        (_tags_of(drop='ICC_Profile:ProfileDescription'), 'srgb'),
        (_tags_of({'ICC_Profile:ProfileDescription': 'Adobe RGB (1998)'}), 'srgb'),
        (_tags_of({'JFIF:XResolution': 72}), 'density'),
        (_tags_of(drop='JFIF:ResolutionUnit'), 'density'),
        (_tags_of({'GPS:GPSLatitude': 38.7}), 'exif'),
        (_tags_of({'ExifIFD:DateTimeOriginal': '2025:01:01 10:00:00'}), 'exif'),
        (_tags_of({'IFD0:Make': 'Camera'}), 'exif'),
    ],
)
def test_a_print_tag_fault_is_named(tags: dict[str, Any], fault: str) -> None:
    assert fault in rows_files.tag_faults(tags)


def test_a_density_per_centimetre_is_read_as_per_inch() -> None:
    cm = {'JFIF:XResolution': 118.11, 'JFIF:ResolutionUnit': 2}
    assert rows_files.density_ppi(cm) == pytest.approx(300.0, abs=0.1)
    assert rows_files.density_ppi({'IFD0:XResolution': 300, 'IFD0:ResolutionUnit': 2}) == 300.0
    assert rows_files.density_ppi({}) is None


def test_print_sizes_are_300_ppi_pixel_counts_within_one() -> None:
    four_by_six = {'width_mm': 101.6, 'height_mm': 152.4}
    assert rows_files.expected_pixels(four_by_six) == (1800, 1200)
    slot = {'crop': [0, 0, 1, 1], 'ppi_level': 'ok'}
    photo = {'width': 6000, 'height': 4000}
    assert not rows_files.size_fault((1800, 1200), four_by_six, slot, photo)
    assert not rows_files.size_fault((1200, 1801), four_by_six, slot, photo)
    assert rows_files.size_fault((1810, 1200), four_by_six, slot, photo)
    assert rows_files.size_fault((1800, 1000), four_by_six, slot, photo)


def test_a_print_is_read_against_its_own_size_not_another_of_the_same_aspect() -> None:
    """10 x 15 cm, 4 x 6 in and 8 x 12 in are all 3:2: a right 10 x 15 cm file is not a wrong 4 x 6."""
    ten_by_fifteen = {'width_mm': 100.0, 'height_mm': 150.0}
    slot = {'crop': [0, 0, 1, 1], 'ppi_level': 'ok'}
    assert not rows_files.size_fault(
        (1772, 1181), ten_by_fifteen, slot, {'width': 6000, 'height': 4000}
    )


def test_a_print_at_its_crops_own_pixels_passes_only_with_its_level_served() -> None:
    eight_by_twelve = {'width_mm': 203.2, 'height_mm': 304.8}
    photo = {'width': 2834, 'height': 1890}
    soft = {'crop': [0, 0, 1, 1], 'ppi_level': 'soft'}
    assert not rows_files.size_fault((2834, 1890), eight_by_twelve, soft, photo)
    assert rows_files.size_fault((2834, 1890), eight_by_twelve, {**soft, 'ppi_level': 'ok'}, photo)
    assert rows_files.size_fault(
        (2700, 1800), eight_by_twelve, soft, photo
    )  # neither 300 ppi nor its own


def _prints_kit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **faults: Any
) -> tuple[kit_mod.Kit, FakePrints]:
    k, api = _kit(tmp_path, profiles=[PROFILE], photo_size=(5000, 3500), **faults)
    tags = {'GPS:GPSLatitude': 1.0, **GOOD_TAGS} if faults.get('bad_tags') else GOOD_TAGS
    monkeypatch.setattr(rows_files, 'read_tags', lambda paths: {p.name: tags for p in paths})
    return k, api


@needs_font
def test_prints_at_every_size_pass_the_size_tag_and_zip_bars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    k, _api = _prints_kit(tmp_path, monkeypatch)
    counts = {r['bar']: r['k'] for r in rows_files.row_prints(k)}
    assert counts == {'prints_size': 0, 'prints_tags': 0, 'prints_zip': 0}


@needs_font
def test_a_print_at_its_crops_own_pixels_with_soft_served_passes_the_size_bar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    k, _api = _prints_kit(tmp_path, monkeypatch, own_pixels=True)
    assert next(r for r in rows_files.row_prints(k) if r['bar'] == 'prints_size')['k'] == 0


@needs_font
@pytest.mark.parametrize(
    ('fault', 'bar'),
    [
        ('wrong_pixels', 'prints_size'),
        ('own_pixels_unwarned', 'prints_size'),
        ('bad_tags', 'prints_tags'),
        ('zip_short', 'prints_zip'),
    ],
)
def test_a_planted_prints_fault_is_counted_by_its_bar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str, bar: str
) -> None:
    k, _api = _prints_kit(tmp_path, monkeypatch, **{fault: True})
    assert next(r for r in rows_files.row_prints(k) if r['bar'] == bar)['k'] > 0


@needs_font
def test_too_few_high_resolution_photos_stop_the_prints_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    k, _api = _kit(tmp_path)  # the fake's photos are 4,000 px wide
    with pytest.raises(SystemExit) as stop:
        rows_files.row_prints(k)
    assert stop.value.code == EXIT_PRECONDITION
    assert 'reach 4300 px' in capsys.readouterr().err


@needs_font
def test_a_contact_sheet_and_a_collage_that_follow_the_rules_pass(tmp_path: Path) -> None:
    k, _api = _kit(tmp_path)
    rows = {r['bar']: r for r in rows_files.row_sheets(k)}
    assert {name: row['k'] for name, row in rows.items()} == {
        'sheets_contact': 0, 'sheets_collage_coverage': 0, 'sheets_collage_aspect': 0, 'sheets_collage_crop': 0,
    }  # fmt: skip
    assert rows['sheets_contact']['n'] == 300
    assert [c.label for c in k.cases.all()] == ['contact', 'collage']


@needs_font
@pytest.mark.parametrize(
    ('fault', 'bar'),
    [
        ('sheet_missing', 'sheets_contact'),
        ('sheet_unordered', 'sheets_contact'),
        ('no_dates', 'sheets_contact'),
        ('collage_gap', 'sheets_collage_coverage'),
        ('collage_crop', 'sheets_collage_crop'),
    ],
)
def test_a_planted_sheet_fault_is_counted_by_its_bar(tmp_path: Path, fault: str, bar: str) -> None:
    k, _api = _kit(tmp_path, **{fault: True})
    assert next(r for r in rows_files.row_sheets(k) if r['bar'] == bar)['k'] > 0


# ------------------------------------------------------------------ the vision check and the timing


def test_the_rubric_names_every_question_the_judge_answers() -> None:
    assert [k for k, _ in vision.RUBRIC][:7] == list(vision.DEFECT_KEYS)
    for key, question in vision.RUBRIC:
        assert f'- {key}: {question}' in vision.RUBRIC_TEXT
    assert 'tofu' in vision.RUBRIC_TEXT
    assert vision.RATINGS == ('good', 'fair', 'poor')


def test_ssim_is_one_for_equal_images_and_low_for_different_ones() -> None:
    import numpy as np

    rng = np.random.default_rng(0)
    a = rng.integers(0, 256, (64, 64)).astype(np.uint8)
    assert vision.ssim(a, a) == pytest.approx(1.0)
    assert vision.ssim(a, 255 - a) < 0.5
    assert (
        vision.ssim(np.full((32, 32), 200, np.uint8), np.full((32, 32), 20, np.uint8))
        < vision.SSIM_MIN
    )


def test_pages_are_rendered_at_100_dpi(tmp_path: Path) -> None:
    pdf = build(tmp_path, Plan(pages=(('a',), ('b',), ('c',))))
    pages = vision.render_pages(pdf, tmp_path / 'png')
    assert [p.name for p in pages] == ['p001.png', 'p002.png', 'p003.png']
    with Image.open(pages[0]) as picture:
        width, height = picture.size  # 216 x 222 pt at 100 dpi, pdfium rounds a fraction up
        assert (width, height) == (300, 309)
    vision.overview(pages, tmp_path / 'overview.png')
    assert (tmp_path / 'overview.png').is_file()


def test_the_reference_is_the_photos_crop_cut_from_its_oriented_original() -> None:
    left_red = Image.new('RGB', (80, 40), (0, 0, 255))
    left_red.paste((255, 0, 0), (0, 0, 40, 40))
    exif = Image.Exif()
    exif[0x0112] = (
        6  # stored sideways: displayed turned a quarter to the right, the left half on top
    )
    out = io.BytesIO()
    left_red.save(out, 'JPEG', quality=100, exif=exif)
    grey = vision.oriented_grey(out.getvalue())
    assert grey.size == (40, 80)
    top, bottom = grey.crop((0, 0, 40, 40)), grey.crop((0, 40, 40, 80))
    assert np.asarray(top).mean() == pytest.approx(76, abs=12)  # grey of red
    assert np.asarray(bottom).mean() == pytest.approx(29, abs=12)  # grey of blue


def test_the_picture_a_slot_draws_is_compared_at_a_bounded_size_with_its_cut() -> None:
    crop = [0.1, 0.2, 0.9, 0.8]
    faithful = _cut('img3', crop)
    assert vision.picture_similarity(faithful, _original('img3'), crop) >= vision.SSIM_MIN
    assert vision.picture_similarity(_cut('img4', crop), _original('img3'), crop) < vision.SSIM_MIN
    huge = faithful.resize((3000, 1500))
    assert vision.picture_similarity(huge, _original('img3'), crop) >= vision.SSIM_MIN


def _fine_original() -> bytes:
    """A photo of fine texture at its own pixels (grain, leaves): one pixel of offset matters here."""
    noise = np.random.default_rng(7).integers(0, 256, (240, 320), dtype=np.uint8)
    out = io.BytesIO()
    Image.fromarray(noise).save(out, 'JPEG', quality=95)
    return out.getvalue()


def _placed_at_own_pixels(original: bytes, crop: list[float], dx: int, dy: int) -> Image.Image:
    """The cut placed at the photo's own pixels, moved ``dx``, ``dy`` pixels (the engine rounds the crop on whole pixels)."""
    with Image.open(io.BytesIO(original)) as photo:
        w, h = photo.size
        box = (
            round(crop[0] * w) + dx,
            round(crop[1] * h) + dy,
            round(crop[2] * w) + dx,
            round(crop[3] * h) + dy,
        )
        return photo.convert('RGB').crop(box)


def test_a_right_photo_placed_a_pixel_off_at_its_own_resolution_passes_the_ssim_bar() -> None:
    original, crop = _fine_original(), [0.1, 0.1, 0.8, 0.9]
    for dx, dy in ((1, 0), (0, -1), (-1, 1), (2, 2)):
        picture = _placed_at_own_pixels(original, crop, dx, dy)
        assert vision.picture_similarity(picture, original, crop) >= vision.SSIM_MIN, (dx, dy)


def test_a_right_photo_cut_a_pixel_wider_at_its_own_resolution_passes_the_ssim_bar() -> None:
    """The engine may round the crop's far edge the other way: 297 px held where the kit's rounding cuts 296."""
    original, crop = _fine_original(), [0.1, 0.1, 0.8, 0.9]
    with Image.open(io.BytesIO(original)) as photo:
        w, h = photo.size
        box = (round(crop[0] * w), round(crop[1] * h), round(crop[2] * w) + 1, round(crop[3] * h))
        wider = photo.convert('RGB').crop(box)
    assert vision.picture_similarity(wider, original, crop) >= vision.SSIM_MIN


def test_a_photo_tagged_adobe_rgb_is_compared_in_srgb_as_the_engine_writes_it() -> None:
    """The engine converts a tagged photo to sRGB; the reference must too, or the tone change reads as another picture
    (0.92 against the untagged reading on this photo)."""
    icc = (
        Path(__file__).resolve().parents[1] / 'fixtures' / 'icc' / 'AdobeCompat-v4.icc'
    ).read_bytes()
    noise = np.random.default_rng(11).integers(0, 256, (24, 32, 3), dtype=np.uint8)
    photo = Image.fromarray(noise).resize((320, 240), Image.Resampling.BICUBIC)
    out = io.BytesIO()
    photo.save(out, 'JPEG', quality=95, icc_profile=icc)
    srgb = ImageCms.profileToProfile(
        photo, ImageCms.ImageCmsProfile(io.BytesIO(icc)), vision.SRGB, outputMode='RGB'
    )
    assert srgb is not None
    assert vision.picture_similarity(srgb, out.getvalue(), [0, 0, 1, 1]) >= vision.SSIM_MIN


def test_a_cut_moved_beyond_the_search_or_another_photo_still_fails_the_ssim_bar() -> None:
    original, crop = _fine_original(), [0.1, 0.1, 0.8, 0.9]
    assert (
        vision.picture_similarity(_placed_at_own_pixels(original, crop, 6, 0), original, crop)
        < vision.SSIM_MIN
    )
    other = np.random.default_rng(8).integers(0, 256, (240, 320), dtype=np.uint8)
    out = io.BytesIO()
    Image.fromarray(other).save(out, 'JPEG', quality=95)
    wrong = _placed_at_own_pixels(out.getvalue(), crop, 0, 0)
    assert vision.picture_similarity(wrong, original, crop) < vision.SSIM_MIN


def _judged(path: Path, **change: Any) -> None:
    """Fill ``judgements.json`` the way a judge would: no defect, every page good, then apply ``change`` to page 1."""
    data = json.loads(path.read_text())
    for entry in data['pages'].values():
        entry['answers'] = {key: False for key, _ in vision.RUBRIC}
        entry['rating'] = 'good'
    first = next(iter(data['pages'].values()))
    first.update(change)
    path.write_text(json.dumps(data))


@needs_font
def test_prepare_renders_every_page_and_writes_the_template_the_judge_fills(tmp_path: Path) -> None:
    k, _api = _kit(tmp_path)
    rows_book.row_book(k)
    assert vision.vision_prepare(k) == 0
    root = tmp_path / 'vision' / 'prj'
    template = json.loads((root / 'judgements.json').read_text())
    assert len(template['pages']) == 3  # title page and two chapters
    assert all(
        e['rating'] is None and set(e['answers'].values()) == {None}
        for e in template['pages'].values()
    )
    assert 'tofu' in template['rubric']
    mechanical = json.loads((root / 'mechanical.json').read_text())
    assert mechanical['measured'] is True
    assert (
        len(mechanical['ssim']) == 24
    )  # every photo slot of the two chapters, the title page has none
    assert min(mechanical['ssim']) >= vision.SSIM_MIN
    assert mechanical['pages_per_minute'] > 0
    assert (root / 'doc0' / 'overview.png').is_file()


@needs_font
def test_score_refuses_a_file_with_a_page_the_judge_did_not_answer(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    k, _api = _kit(tmp_path)
    rows_book.row_book(k)
    vision.vision_prepare(k)
    with pytest.raises(SystemExit) as stop:
        vision.vision_score(k)
    assert stop.value.code == EXIT_PRECONDITION
    assert 'not judged' in capsys.readouterr().err


@needs_font
def test_score_counts_defect_pages_good_pages_and_the_mechanical_result(tmp_path: Path) -> None:
    k, _api = _kit(tmp_path)
    rows_book.row_book(k)
    vision.vision_prepare(k)
    path = tmp_path / 'vision' / 'prj' / 'judgements.json'
    _judged(path)
    rows = _by(vision.vision_score(k))
    assert (rows['vision_defect_pages']['k'], rows['vision_pages_good']['k']) == (0, 3)
    assert (rows['vision_ssim_below_95']['k'], rows['vision_ssim_below_95']['n']) == (0, 24)
    _judged(
        path, rating='poor', answers={**{key: False for key, _ in vision.RUBRIC}, 'face_cut': True}
    )
    rows = _by(vision.vision_score(k))
    assert (rows['vision_defect_pages']['k'], rows['vision_pages_good']['k']) == (1, 2)


def _shifted(image_id: str, crop: list[float]) -> Image.Image:
    return _cut(image_id, [crop[0] + 0.4, crop[1], crop[2] + 0.4, crop[3]])


def _other(image_id: str, crop: list[float]) -> Image.Image:
    return _cut(f'img{int(image_id.removeprefix("img")) + 1}', crop)


def _turned(image_id: str, crop: list[float]) -> Image.Image:
    return _cut(image_id, crop).rotate(180)


@needs_font
@pytest.mark.parametrize('draw', [_shifted, _other, _turned])
def test_a_slot_that_draws_another_cut_than_the_layout_asked_fails_the_ssim_bar(
    tmp_path: Path, draw: Any
) -> None:
    k, _api = _kit(
        tmp_path, picture=draw, crops={f'img{i}': [0.0, 0.0, 0.6, 1.0] for i in range(300)}
    )
    rows_book.row_book(k)
    vision.vision_prepare(k)
    mechanical = json.loads((tmp_path / 'vision' / 'prj' / 'mechanical.json').read_text())
    assert mechanical['measured'] is True
    assert max(mechanical['ssim']) < vision.SSIM_MIN
    _judged(tmp_path / 'vision' / 'prj' / 'judgements.json')
    row = _by(vision.vision_score(k))['vision_ssim_below_95']
    assert (row['k'], row['n']) == (24, 24)
    assert row['verdict'] == 'fail'


@needs_font
def test_a_pdf_with_fewer_pictures_than_slots_is_not_measured_and_says_why(tmp_path: Path) -> None:
    k, _api = _kit(tmp_path, drop_picture=True)
    rows_book.row_book(k)
    vision.vision_prepare(k)
    path = tmp_path / 'vision' / 'prj' / 'judgements.json'
    mechanical = json.loads((tmp_path / 'vision' / 'prj' / 'mechanical.json').read_text())
    assert mechanical['measured'] is False
    assert '23 pictures' in mechanical['reason']
    _judged(path)
    row = _by(vision.vision_score(k))['vision_ssim_below_95']
    assert row['verdict'] == 'not_measured'
    assert '23 pictures' in row['reason']


@needs_font
def test_the_crops_row_scores_every_placed_picture_without_a_judge(tmp_path: Path) -> None:
    k, _api = _kit(tmp_path)
    rows_book.row_book(k)
    row = _by(vision.row_crops(k))['vision_ssim_below_95']
    assert (row['k'], row['n'], row['verdict']) == (0, 24, 'pass')
    assert not (tmp_path / 'vision').exists()  # nothing rendered, no judgements.json


@needs_font
def test_the_crops_row_fails_a_slot_that_draws_another_photo(tmp_path: Path) -> None:
    k, _api = _kit(
        tmp_path, picture=_other, crops={f'img{i}': [0.0, 0.0, 0.6, 1.0] for i in range(300)}
    )
    rows_book.row_book(k)
    row = _by(vision.row_crops(k))['vision_ssim_below_95']
    assert (row['k'], row['n'], row['verdict']) == (24, 24, 'fail')


@needs_font
def test_the_crops_row_says_why_when_pictures_and_slots_do_not_pair(tmp_path: Path) -> None:
    k, _api = _kit(tmp_path, drop_picture=True)
    rows_book.row_book(k)
    row = _by(vision.row_crops(k))['vision_ssim_below_95']
    assert row['verdict'] == 'not_measured'
    assert '23 pictures' in row['reason']


def test_the_crops_row_is_part_of_all_and_listed_in_the_kit() -> None:
    assert 'crops' in kit.build_parser().format_help()


def test_the_kit_no_longer_reads_crop_files() -> None:
    assert '--crops' not in kit.build_parser().format_help()


@needs_font
def test_the_judges_unanswered_question_counts_as_not_judged(tmp_path: Path) -> None:
    k, _api = _kit(tmp_path)
    rows_book.row_book(k)
    vision.vision_prepare(k)
    path = tmp_path / 'vision' / 'prj' / 'judgements.json'
    _judged(path, answers={'face_cut': False})
    with pytest.raises(SystemExit):
        vision.vision_score(k)


@needs_font
def test_only_the_documents_the_judge_reads_are_rendered(tmp_path: Path) -> None:
    k, _api = _kit(tmp_path)
    rows_book.row_book_sources(k)  # recorded as book_sources: not part of the vision set
    with pytest.raises(SystemExit):
        vision.vision_cases(k)


@needs_font
def test_every_exported_document_records_its_timings(tmp_path: Path) -> None:
    k, _api = _kit(tmp_path)
    rows_book.row_book(k)
    [case] = k.cases.all()
    assert set(case.extra) >= {'layout_s', 'export_s', 'pages', 'bytes'}
    assert case.extra['pages'] == 3


@needs_font
def test_the_timing_report_lists_each_document_and_names_what_it_cannot_measure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    k, _api = _kit(tmp_path)
    rows_book.row_book(k)
    kit.print_timing(k)
    out = capsys.readouterr().out
    assert 'bytes per page' in out
    assert 'peak memory of the program: not measured' in out


def test_the_prints_list_is_paged_at_the_routes_own_maximum() -> None:
    assert kit_mod.route_page_limit('/library/prints') == PRINTS_LIST_MAX


@needs_font
def test_the_book_row_forgets_the_books_of_memories_built_before(tmp_path: Path) -> None:
    """Memories built again get new ids: the earlier books must not stay recorded for the vision and faces rows."""
    k, _api = _kit(tmp_path)
    k.cases.add(
        kit_mod.Case(
            library='prj',
            row='book',
            label='old-memory',
            print_id='old',
            kind='book',
            media='pdf',
            file='old.pdf',
        )
    )
    rows_book.row_book(k)
    assert 'old' not in {c.print_id for c in k.cases.all()}


@needs_font
def test_book_sources_counts_a_prints_list_longer_than_one_page(tmp_path: Path) -> None:
    """A library with more documents than one page: the count follows ``after`` to the end instead of looping."""
    k, _api = _kit(tmp_path, profiles=[PROFILE, BOOK_SHOP], padding=120)
    rows = {r['bar']: r for r in rows_book.row_book_sources(k)}
    assert rows['sources_too_few']['k'] == 0
