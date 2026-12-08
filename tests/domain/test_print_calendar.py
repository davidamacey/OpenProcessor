"""Printed calendar: 13 pages, grids that equal Python's ``calendar``, marks inside their cells (chapter 12, L-LO2)."""

from __future__ import annotations

import calendar
import random
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest
from PIL import ImageFont

from src.domain import print_calendar as pc, print_words
from src.domain.date_words import month_words, weekday_words
from src.domain.framing import PhotoSubject, frame_to_aspect
from src.domain.holidays import holidays_in
from src.domain.print_geometry import Box, Page, PageSize, Profile, load_catalogue
from src.domain.print_layout import BookPhoto, keep_of, load_templates
from src.domain.print_words import WARNING_WORDS


_CATALOGUE = load_catalogue()
OFFICE = _CATALOGUE.profile('office')
SHOP = _CATALOGUE.profile('shop_bleed')
A4 = _CATALOGUE.page_size('a4_portrait')
A4_WIDE = _CATALOGUE.page_size('a4_landscape')
_WEEKS = 6
_FONT = Path(__file__).parents[2] / 'engine/crates/op_print/assets/fonts/NotoSans-Regular.ttf'
_ASCENT_PLUS_DESCENT_EM = 1.362
_LINE_PITCH_EM = 1.25
_COLUMNS = 7


def _photo(key: int, width: int = 6000, height: int = 4000, faces: tuple = ()) -> BookPhoto:
    return BookPhoto(key, PhotoSubject(width, height, faces=faces))


def _photos(year: int, start_month: int = 1) -> dict[tuple[int, int], BookPhoto]:
    out = {}
    for k in range(12):
        index = start_month - 1 + k
        out[(year + index // 12, index % 12 + 1)] = _photo(k + 1)
    return out


def _calendar(
    year: int = 2027,
    start_month: int = 1,
    first_weekday: int | None = 0,
    marks: Sequence[pc.CalendarMark] = (),
    profile: Profile = OFFICE,
    page_size: PageSize = A4,
    photos: Mapping[tuple[int, int], BookPhoto] | None = None,
    **kw: object,
) -> pc.CalendarLayout:
    return pc.layout_calendar(
        year,
        start_month,
        first_weekday,
        _photos(year, start_month) if photos is None else photos,
        marks,
        profile,
        page_size,
        title='Our year',
        **kw,  # type: ignore[arg-type]
    )


def _texts(page: Page, role: str) -> list:
    return [t for t in page.texts if t.role == role]


def _contains(outer: Box, inner: Box, tol: float = 1e-6) -> bool:
    return (
        outer[0] - tol <= inner[0]
        and outer[1] - tol <= inner[1]
        and inner[2] <= outer[2] + tol
        and inner[3] <= outer[3] + tol
    )


def _grid_read_back(page: Page) -> list[list[int]]:
    """The month grid as a reader of the page sees it: the day numbers by their place, 0 for no number."""
    columns = sorted(t.box_mm[0] for t in _texts(page, 'weekday'))
    days = _texts(page, 'day')
    row_tops = sorted({t.box_mm[1] for t in days})
    grid = [[0] * _COLUMNS for _ in row_tops]
    for t in days:
        col = min(range(_COLUMNS), key=lambda c: abs(columns[c] - t.box_mm[0]))
        row = row_tops.index(t.box_mm[1])
        grid[row][col] = int(t.text)
    return grid


def _week_starts_with(layout: pc.CalendarLayout) -> str:
    return _texts(layout.pages[1], 'weekday')[0].text


def _cell_of(page: Page, day: int) -> Box:
    """The cell outline that holds the number ``day``."""
    number = next(t for t in _texts(page, 'day') if t.text == str(day))
    return next(s.box_mm for s in page.shapes if _contains(s.box_mm, number.box_mm))


def test_the_calendar_is_a_cover_and_twelve_month_pages() -> None:
    layout = _calendar()
    assert len(layout.pages) == 13
    assert [p.role for p in layout.pages] == ['cover'] + ['month'] * 12
    assert len({p.page_id for p in layout.pages}) == 13


@pytest.mark.parametrize('year', [2027, 2028])
@pytest.mark.parametrize('first_weekday', [calendar.MONDAY, calendar.SUNDAY, calendar.SATURDAY])
def test_every_grid_equals_the_calendar_module(year: int, first_weekday: int) -> None:
    layout = _calendar(year=year, first_weekday=first_weekday)
    differences = 0
    for month, page in enumerate(layout.pages[1:], start=1):
        expected = calendar.Calendar(first_weekday).monthdayscalendar(year, month)
        assert len(expected) <= _WEEKS
        differences += _grid_read_back(page) != expected
        assert [t.text for t in _texts(page, 'weekday')] == list(weekday_words(first_weekday))
    assert differences == 0


def test_a_calendar_starting_in_september_runs_into_the_next_year() -> None:
    layout = _calendar(year=2027, start_month=9)
    titles = [_texts(p, 'month')[0].text for p in layout.pages[1:]]
    assert titles[0] == month_words(2027, 9)
    assert titles[3] == month_words(2027, 12)
    assert titles[4] == month_words(2028, 1)
    assert titles[-1] == month_words(2028, 8)
    january = layout.pages[5]
    assert _grid_read_back(january) == calendar.Calendar(0).monthdayscalendar(2028, 1)
    february = layout.pages[6]
    assert _grid_read_back(february) == calendar.Calendar(0).monthdayscalendar(2028, 2)
    assert '29' in {t.text for t in _texts(february, 'day')}


def _birthday(text: str, day: int = 29, month: int = 2) -> pc.CalendarMark:
    return pc.CalendarMark(month, day, 'birthday', text)


def _mark_texts(page: Page) -> list:
    return [t for t in page.texts if t.role in ('holiday', 'birthday', 'caption')]


def test_a_leap_day_birthday_is_on_the_28th_in_a_common_year_and_the_29th_in_a_leap_year() -> None:
    marks = [_birthday('Ada')]
    common = _calendar(year=2027, marks=marks).pages[2]
    leap = _calendar(year=2028, marks=marks).pages[2]
    for page, day in ((common, 28), (leap, 29)):
        [mark] = _mark_texts(page)
        assert mark.text == 'Ada'
        assert _contains(_cell_of(page, day), mark.box_mm)
    assert '29' not in {t.text for t in _texts(common, 'day')}


def test_a_29_february_holiday_of_every_year_is_left_out_of_a_common_year() -> None:
    marks = [pc.CalendarMark(2, 29, 'holiday', 'Leap day')]
    assert _mark_texts(_calendar(year=2027, marks=marks).pages[2]) == []
    [shown] = _mark_texts(_calendar(year=2028, marks=marks).pages[2])
    assert _contains(_cell_of(_calendar(year=2028, marks=marks).pages[2], 29), shown.box_mm)


def test_a_mark_of_one_year_is_not_shown_in_the_other_year_of_a_crossing_calendar() -> None:
    marks = [
        pc.CalendarMark(1, 1, 'holiday', 'New Year 2028', year=2028),
        pc.CalendarMark(1, 1, 'holiday', 'New Year 2027', year=2027),
    ]
    layout = _calendar(year=2027, start_month=9, marks=marks)
    assert [t.text for t in _mark_texts(layout.pages[5])] == ['New Year 2028']
    assert all(_mark_texts(p) == [] for i, p in enumerate(layout.pages) if i != 5)


def test_holidays_of_the_holidays_package_land_in_the_cell_of_their_day() -> None:
    found = holidays_in('US', None, 2027, 2028)
    marks = [pc.CalendarMark(h.day.month, h.day.day, 'holiday', h.name, h.day.year) for h in found]
    layout = _calendar(year=2027, first_weekday=calendar.SUNDAY, marks=marks)
    independence = next(h for h in found if h.day.month == 7 and h.day.day == 4)
    page = layout.pages[7]
    texts = [t.text for t in _mark_texts(page)]
    assert independence.name in texts or any(x.endswith('…') for x in texts)
    mark = next(t for t in _mark_texts(page) if t.text.startswith(independence.name[:8]))
    assert _contains(_cell_of(page, 4), mark.box_mm)


def test_marks_never_leave_their_cell_and_never_overlap() -> None:
    rng = random.Random(7)
    marks = [
        pc.CalendarMark(
            m,
            d,
            rng.choice(('holiday', 'birthday')),
            'x' * rng.randint(1, 60),
            year=None,
        )
        for m in range(1, 13)
        for d in range(1, 29)
        for _ in range(rng.choice((0, 0, 1, 2, 5, 9)))
    ]
    for page_size in (A4, A4_WIDE):
        layout = _calendar(marks=marks, page_size=page_size)
        for page in layout.pages[1:]:
            cells = [s.box_mm for s in page.shapes]
            for t in _mark_texts(page):
                holders = [c for c in cells if _contains(c, t.box_mm)]
                assert len(holders) == 1, (page.page_id, t.text)
            by_cell: dict[Box, list] = {}
            for t in _mark_texts(page):
                by_cell.setdefault(next(c for c in cells if _contains(c, t.box_mm)), []).append(t)
            for texts in by_cell.values():
                tops = sorted(t.box_mm[1] for t in texts)
                assert len(set(tops)) == len(tops)


def test_a_cell_with_more_marks_than_fit_shows_the_first_and_the_count_of_the_rest() -> None:
    marks = [pc.CalendarMark(3, 9, 'birthday', f'Person {i}') for i in range(12)]
    page = _calendar(marks=marks).pages[3]
    shown = _mark_texts(page)
    assert shown[0].text == 'Person 0'
    assert shown[-1].role == 'caption'
    assert shown[-1].text == f'+{12 - (len(shown) - 1)}'
    assert 2 <= len(shown) < 12
    assert [t.text for t in shown[:-1]] == [f'Person {i}' for i in range(len(shown) - 1)]


def test_marks_that_fit_are_all_shown_holidays_before_birthdays() -> None:
    marks = [
        pc.CalendarMark(3, 9, 'birthday', 'Ben'),
        pc.CalendarMark(3, 9, 'holiday', 'A holiday'),
    ]
    page = _calendar(marks=marks).pages[3]
    assert [(t.role, t.text) for t in _mark_texts(page)] == [
        ('holiday', 'A holiday'),
        ('birthday', 'Ben'),
    ]


def _lines_in_font(text: str, size_pt: float, width_mm: float) -> int:
    """How many lines the real Noto Sans needs for ``text`` at ``size_pt`` in ``width_mm`` (greedy word wrap)."""
    font = ImageFont.truetype(str(_FONT), 1000)
    limit = width_mm / pc.MM_PER_INCH * pc.POINTS_PER_INCH / size_pt * 1000
    lines, line = 1, ''
    for word in text.split():
        trial = f'{line} {word}'.strip()
        if font.getlength(trial) <= limit:
            line = trial
        else:
            lines += 1
            line = word
    return lines


def _box_lines(box: Box, size_pt: float) -> int:
    """Lines the program's block formula puts in ``box`` at ``size_pt`` (``engine/crates/op_print/src/pdf/text.rs``)."""
    height_pt = (box[3] - box[1]) / pc.MM_PER_INCH * pc.POINTS_PER_INCH
    one = _ASCENT_PLUS_DESCENT_EM * size_pt
    return 0 if height_pt < one else int((height_pt - one) / (_LINE_PITCH_EM * size_pt)) + 1


@pytest.mark.parametrize(
    'page_size', [A4, A4_WIDE, _CATALOGUE.page_size('a5_portrait')], ids=lambda p: p.page_size_id
)
def test_a_long_label_is_wrapped_and_never_cut_with_an_ellipsis_or_set_too_small(
    page_size: PageSize,
) -> None:
    marks = [
        pc.CalendarMark(1, 18, 'holiday', 'Martin Luther King Jr. Day'),
        pc.CalendarMark(2, 15, 'holiday', "Washington's Birthday"),
        pc.CalendarMark(6, 19, 'holiday', 'Juneteenth National Independence Day'),
        pc.CalendarMark(
            2, 28, 'birthday', "Anna Kitperson's birthday", shorter=("Anna's birthday", 'Anna')
        ),
    ]
    layout = _calendar(marks=marks, page_size=page_size, profile=SHOP)
    shown = [t for p in layout.pages for t in _mark_texts(p)]
    assert len(shown) == 4
    for t in shown:
        assert '…' not in t.text, t.text
        assert t.min_size_pt >= pc.MARK_MIN_PT
        width = t.box_mm[2] - t.box_mm[0]
        assert _lines_in_font(t.text, t.min_size_pt, width) <= _box_lines(t.box_mm, t.min_size_pt)
    # a holiday has no served short form: on the narrow A5 cell its words are cut at a word edge and warned
    warned = [w for w in layout.warnings if w.code == 'text_shortened']
    assert len(warned) == (1 if page_size.page_size_id == 'a5_portrait' else 0)


def test_a_birthday_that_does_not_fit_takes_its_served_short_form() -> None:
    long = "Maximiliane-Charlotte Kitperson's birthday"
    mark = pc.CalendarMark(
        3,
        9,
        'birthday',
        long,
        shorter=("Maximiliane-Charlotte's birthday", 'Maximiliane-Charlotte'),
    )
    a5 = _CATALOGUE.page_size('a5_portrait')
    [shown] = _mark_texts(_calendar(marks=[mark], page_size=a5, profile=SHOP).pages[3])
    assert shown.text in mark.shorter
    assert '…' not in shown.text


def test_a_label_that_fits_no_form_is_cut_without_an_ellipsis_and_warned() -> None:
    page_marks = [pc.CalendarMark(5, 5, 'holiday', 'W' * 200)]
    layout = _calendar(marks=page_marks)
    [mark] = _mark_texts(layout.pages[5])
    assert 1 < len(mark.text) <= mark.max_chars < 200
    assert '…' not in mark.text
    assert [w.code for w in layout.warnings] == ['text_shortened']


def test_the_month_photo_is_framed_to_its_slot_by_frame_to_aspect() -> None:
    face = (0.4, 0.3, 0.48, 0.5)
    layout = _calendar(photos={(2027, m): _photo(m, faces=(face,)) for m in range(1, 13)})
    for page in layout.pages[1:]:
        [slot] = page.slots
        w, h = slot.box_mm[2] - slot.box_mm[0], slot.box_mm[3] - slot.box_mm[1]
        subject = PhotoSubject(6000, 4000, faces=(face,))
        crop = frame_to_aspect(subject, w / h, keep=keep_of(page.frame, slot.box_mm))
        assert crop is not None
        assert slot.crop == pytest.approx(crop, abs=1e-6)
        assert slot.fit == 'fill'
        pixel_aspect = (slot.crop[2] - slot.crop[0]) * 6000 / ((slot.crop[3] - slot.crop[1]) * 4000)
        assert pixel_aspect == pytest.approx(w / h, rel=0.005)
        assert slot.ladder_px >= 1200


def test_a_face_the_slot_would_cut_shows_the_photo_whole_with_a_warning() -> None:
    face = (0.0, 0.1, 0.06, 0.25)
    photos = {(2027, m): _photo(m, faces=(face,)) for m in range(1, 13)}
    layout = _calendar(photos=photos)
    [slot] = layout.pages[1].slots
    assert slot.fit == 'whole'
    assert {w.code for w in layout.warnings} == {'photo_shown_whole'}


def test_the_photo_slot_runs_into_the_bleed_of_a_shop_profile() -> None:
    layout = _calendar(profile=SHOP)
    [slot] = layout.pages[1].slots
    bleed = SHOP.bleed_mm
    assert slot.box_mm[:2] == (-bleed, -bleed)
    assert slot.box_mm[2] == pytest.approx(A4.width_mm + bleed)
    for page in layout.pages:
        assert page.frame.bleed_mm == bleed


def test_a_month_without_a_photo_has_no_slot_and_a_warning() -> None:
    photos = _photos(2027)
    del photos[(2027, 4)]
    layout = _calendar(photos=photos)
    assert layout.pages[4].slots == ()
    [warning] = layout.warnings
    assert (warning.code, warning.page_id) == ('month_without_photo', layout.pages[4].page_id)
    assert warning.code in WARNING_WORDS


def test_the_cover_holds_the_title_the_year_and_the_cover_photo() -> None:
    layout = _calendar(cover_photo=_photo(99))
    cover = layout.pages[0]
    assert [t.text for t in cover.texts] == ['Our year', '2027']
    assert [s.photo_key for s in cover.slots] == [99]
    crossing = _calendar(start_month=9)
    assert crossing.pages[0].texts[1].text == f'{month_words(2027, 9)} to {month_words(2028, 8)}'
    assert _calendar().pages[0].slots == ()


def test_the_week_starts_where_the_library_country_does_by_default() -> None:
    us = _calendar(first_weekday=None, holiday_country='US')
    assert _week_starts_with(us) == 'Sunday'
    assert _grid_read_back(us.pages[1]) == calendar.Calendar(calendar.SUNDAY).monthdayscalendar(
        2027, 1
    )
    de = _calendar(first_weekday=None, holiday_country='DE')
    assert _week_starts_with(de) == 'Monday'
    none = _calendar(first_weekday=None)
    assert _week_starts_with(none) == 'Monday'
    explicit = _calendar(first_weekday=calendar.SATURDAY, holiday_country='US')
    assert _week_starts_with(explicit) == 'Saturday'


def test_every_text_and_cell_lies_inside_the_safe_area_on_both_orientations() -> None:
    for page_size in (A4, A4_WIDE, _CATALOGUE.page_size('letter_portrait')):
        for page in _calendar(page_size=page_size).pages:
            safe = page.frame.safe_box
            for t in page.texts:
                assert _contains(safe, t.box_mm), (page.page_id, t.role, t.box_mm)
            for s in page.shapes:
                assert _contains(safe, s.box_mm)
            for slot in page.slots:
                assert slot.box_mm[3] <= safe[3] + 1e-6


def test_the_grid_cells_do_not_overlap_the_photo_or_the_month_title() -> None:
    for page_size in (A4, A4_WIDE):
        for page in _calendar(page_size=page_size).pages[1:]:
            [slot] = page.slots
            [title] = _texts(page, 'month')
            top = min(s.box_mm[1] for s in page.shapes)
            assert top >= slot.box_mm[3] - 1e-6
            assert top >= title.box_mm[3] - 1e-6


def test_a_profile_that_cannot_print_calendars_is_refused() -> None:
    with pytest.raises(ValueError, match='calendar'):
        _calendar(profile=_CATALOGUE.profile('prodigi_book'))


def test_the_calendar_templates_are_data() -> None:
    ids = {t.template_id for t in load_templates() if t.kind == 'calendar'}
    assert {'calendar_cover', 'calendar_month_portrait', 'calendar_month_landscape'} <= ids
    layout = _calendar()
    assert layout.pages[0].template_id == 'calendar_cover'
    assert {p.template_id for p in layout.pages[1:]} == {'calendar_month_portrait'}
    wide = _calendar(page_size=A4_WIDE)
    assert {p.template_id for p in wide.pages[1:]} == {'calendar_month_landscape'}


def test_a_cell_too_small_for_a_mark_and_the_count_shows_the_first_mark_and_warns() -> None:
    marks = [pc.CalendarMark(3, 9, 'birthday', f'Person {i}') for i in range(5)]
    square = _CATALOGUE.page_size('square_210')
    layout = _calendar(marks=marks, page_size=square, profile=SHOP)
    assert [t.text for t in _mark_texts(layout.pages[3])] == ['Person 0']
    assert [w.code for w in layout.warnings] == ['marks_hidden']
    assert 'marks_hidden' in WARNING_WORDS


def test_a_birthday_has_its_first_name_forms_as_shorter_texts() -> None:
    assert print_words.birthday_shorter('Anna Kitperson') == ("Anna's birthday", 'Anna')
    assert print_words.birthday_shorter('Ada') == ('Ada',)
