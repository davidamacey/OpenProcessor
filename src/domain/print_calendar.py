"""Printed calendar (chapter 12, ``INTERFACE.md`` section 6, rule 5): a cover and twelve month pages.

Pure arithmetic over a month's photo, the marks (holidays and birthdays) and a print profile; no
picture, no database, no clock. The month grid is Python's own
(`calendar.Calendar(firstweekday).monthdayscalendar
<https://docs.python.org/3/library/calendar.html#calendar.Calendar.monthdayscalendar>`_): this module
never loops over dates to build a week. Each month page holds the photo slot (framed by
``frame_to_aspect``, the same crop rule as a slideshow and a book), the month's title and a grid of six
week rows under a row of weekday names; the page's template says where the photo and the title lie and
the grid fills the live area below the title. A cell holds its day number and its marks; a cell with
more marks than fit shows the first ones and ``+N`` for the rest, so no text leaves its cell.

A birthday on 29 February shows on 28 February in a common year (the rule ``todays_birthdays`` follows
for the Today card); a holiday dated 29 February exists only in a leap year.
"""

from __future__ import annotations

import calendar
import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

from src.domain.birthday_rule import FEBRUARY, LEAP_DAY, kept_day
from src.domain.date_words import month_words, weekday_words
from src.domain.print_defaults import first_weekday_of
from src.domain.print_geometry import (
    MM_PER_INCH,
    Box,
    Page,
    PageSize,
    Profile,
    Shape,
    TextBox,
    page_frame,
    round_box,
)
from src.domain.print_layout import (
    LayoutWarning,
    PageBuilder,
    Template,
    load_templates,
    shorten_text,
)
from src.domain.print_words import calendar_period_words


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from src.domain.print_layout import BookPhoto


MarkKind = Literal['holiday', 'birthday']

WEEK_ROWS: Final = 6
"""A month never needs more weeks than this (31 days from the last day of a week need six)."""
COLUMNS: Final = 7
POINTS_PER_INCH: Final = 72.0
DAY_PT: Final = 9.0
WEEKDAY_PT: Final = 8.0
MARK_PT: Final = 6.5
"""Sizes for a page 210 mm wide; they scale with the page's short side like a template's."""
MIN_PT_SHARE: Final = 0.7
"""The smallest size a text may be shrunk to, as a share of its size."""
LEADING: Final = 1.3
"""A line is this many times its type size high."""
GLYPH_EM: Final = 0.55
"""The average advance of a glyph of the print fonts in ems (Noto Sans, a safe bound for English)."""
CELL_PAD_MM: Final = 1.0
GRID_GAP_MM: Final = 2.0
HEADER_ROW: Final = 0.55
"""The weekday row is this share of a week row."""
LINE_COLOUR: Final = '#b0b0b0'
BLANK_FILL: Final = '#f3f3f3'
LINE_PT: Final = 0.25
_COLOURS: Final = {
    'weekday': '#444444',
    'day': '#222222',
    'holiday': '#b3261e',
    'birthday': '#1b5fa8',
    'caption': '#444444',
}
_MIN_MARK_LINES: Final = 2


@dataclass(frozen=True)
class CalendarMark:
    """A holiday or a birthday on a day of a month: ``year`` is the one year it falls in (a holiday), or
    ``None`` for every year (a birthday)."""

    month: int
    day: int
    kind: MarkKind
    text: str
    year: int | None = None


@dataclass(frozen=True)
class PagesLayout:
    """The pages of a document and what the layout did that the person may want to see."""

    pages: tuple[Page, ...]
    warnings: tuple[LayoutWarning, ...]


@dataclass(frozen=True)
class CalendarLayout(PagesLayout):
    """The cover and the twelve month pages."""


def template_by_id(templates: Sequence[Template], template_id: str) -> Template:
    """The template named ``template_id`` of ``templates``."""
    for t in templates:
        if t.template_id == template_id:
            return t
    msg = f'no print template {template_id!r}'
    raise ValueError(msg)


def points_to_mm(points: float) -> float:
    """``points`` of type size in millimetres."""
    return points * MM_PER_INCH / POINTS_PER_INCH


def chars_that_fit(width_mm: float, size_pt: float) -> int:
    """How many glyphs of ``size_pt`` an average line of ``width_mm`` holds (at least 1)."""
    return max(1, int(width_mm / (points_to_mm(size_pt) * GLYPH_EM)))


def generated_text(
    text_id: str,
    role: str,
    text: str,
    box: Box,
    size_pt: float,
    *,
    font: str = 'sans',
    align: str = 'left',
    editable: bool = True,
    max_chars: int | None = None,
) -> TextBox:
    """A text the layout made itself (a grid cell's number, a sheet's file name): ``max_chars`` follows
    its box and size unless given, and ``text`` is shortened to it."""
    width = box[2] - box[0]
    limit = chars_that_fit(width, size_pt) if max_chars is None else max_chars
    shown, _cut = shorten_text(text, limit)
    return TextBox(
        text_id=text_id,
        role=role,
        text=shown,
        box_mm=round_box(box),
        size_pt=round(size_pt, 1),
        min_size_pt=round(size_pt * MIN_PT_SHARE, 1),
        font=font,
        align=align,
        colour=_COLOURS.get(role, '#222222'),
        editable=editable,
        max_chars=limit,
    )


def mark_day(mark: CalendarMark, year: int, month: int) -> int | None:
    """The day of ``month`` of ``year`` that ``mark`` shows on, or ``None`` when it does not show there.
    A birthday on 29 February shows on the 28th in a common year; a holiday dated 29 February exists
    only in a leap year."""
    if mark.month != month or (mark.year is not None and mark.year != year):
        return None
    if mark.kind == 'birthday':
        return kept_day(year, mark.month, mark.day)
    if mark.month == FEBRUARY and mark.day == LEAP_DAY and not calendar.isleap(year):
        return None
    return mark.day


class _MonthGrid:
    """The cells of one month page: where each lies and what fits in it."""

    def __init__(self, builder: PageBuilder, title_box: Box) -> None:
        frame = builder.frame
        scale = builder.scale
        safe = frame.safe_box
        top = title_box[3] + GRID_GAP_MM * scale
        self.scale = scale
        self.left = safe[0]
        self.top = top
        self.cell_w = (safe[2] - safe[0]) / COLUMNS
        row_h = (safe[3] - top) / (WEEK_ROWS + HEADER_ROW)
        self.row_h = row_h
        self.head_h = HEADER_ROW * row_h
        self.pad = CELL_PAD_MM * scale
        self.day_pt = DAY_PT * scale
        self.mark_pt = MARK_PT * scale
        self.day_h = points_to_mm(self.day_pt) * LEADING
        free = row_h - 2 * self.pad - self.day_h
        self.line_h = min(points_to_mm(self.mark_pt) * LEADING, free / _MIN_MARK_LINES)
        self.lines = int(free / self.line_h + 1e-9)

    def cell(self, row: int, col: int) -> Box:
        x0 = self.left + col * self.cell_w
        y0 = self.top + self.head_h + row * self.row_h
        return (x0, y0, x0 + self.cell_w, y0 + self.row_h)

    def head(self, col: int) -> Box:
        x0 = self.left + col * self.cell_w
        return (x0, self.top, x0 + self.cell_w, self.top + self.head_h)

    def number_box(self, cell: Box) -> Box:
        return (
            cell[0] + self.pad,
            cell[1] + self.pad,
            cell[2] - self.pad,
            cell[1] + self.pad + self.day_h,
        )

    def mark_box(self, cell: Box, line: int) -> Box:
        y = cell[1] + self.pad + self.day_h + line * self.line_h
        return (cell[0] + self.pad, y, cell[2] - self.pad, y + self.line_h)


def _marks_by_day(
    marks: Sequence[CalendarMark], year: int, month: int
) -> dict[int, list[CalendarMark]]:
    """The marks of a month by day, holidays before birthdays, each kind in the order given."""
    out: dict[int, list[CalendarMark]] = {}
    for kind in ('holiday', 'birthday'):
        for mark in marks:
            day = mark_day(mark, year, month) if mark.kind == kind else None
            if day is not None:
                out.setdefault(day, []).append(mark)
    return out


def _grid_parts(
    page_id: str,
    grid: _MonthGrid,
    year: int,
    month: int,
    first_weekday: int,
    marks: Sequence[CalendarMark],
) -> tuple[list[TextBox], list[Shape]]:
    texts: list[TextBox] = []
    shapes: list[Shape] = []
    for col, name in enumerate(weekday_words(first_weekday)):
        texts.append(
            generated_text(
                f'{page_id}-wd{col}',
                'weekday',
                name,
                grid.head(col),
                WEEKDAY_PT * grid.scale,
                font='sans_bold',
                align='centre',
                editable=False,
                max_chars=max(len(name), chars_that_fit(grid.cell_w, WEEKDAY_PT * grid.scale)),
            )
        )
    by_day = _marks_by_day(marks, year, month)
    weeks = calendar.Calendar(first_weekday).monthdayscalendar(year, month)
    for row, week in enumerate(weeks):
        for col, day in enumerate(week):
            cell = grid.cell(row, col)
            shapes.append(
                Shape(round_box(cell), BLANK_FILL if day == 0 else None, LINE_COLOUR, LINE_PT)
            )
            if day == 0:
                continue
            texts.append(
                generated_text(
                    f'{page_id}-d{day}',
                    'day',
                    str(day),
                    grid.number_box(cell),
                    grid.day_pt,
                    editable=False,
                    max_chars=2,
                )
            )
            texts.extend(_cell_marks(page_id, grid, cell, day, by_day.get(day, [])))
    return texts, shapes


def _cell_marks(
    page_id: str, grid: _MonthGrid, cell: Box, day: int, marks: Sequence[CalendarMark]
) -> list[TextBox]:
    """The marks of a day, one line each; when they do not all fit, the first ones and ``+N``."""
    shown = list(marks) if len(marks) <= grid.lines else list(marks[: grid.lines - 1])
    out = [
        generated_text(
            f'{page_id}-d{day}-m{i}', m.kind, m.text, grid.mark_box(cell, i), grid.mark_pt
        )
        for i, m in enumerate(shown)
    ]
    if len(shown) < len(marks):
        out.append(
            generated_text(
                f'{page_id}-d{day}-more',
                'caption',
                f'+{len(marks) - len(shown)}',
                grid.mark_box(cell, len(shown)),
                grid.mark_pt,
                editable=False,
            )
        )
    return out


def _month_template(templates: Sequence[Template], page_size: PageSize) -> Template:
    landscape = page_size.width_mm > page_size.height_mm
    return template_by_id(
        templates, 'calendar_month_landscape' if landscape else 'calendar_month_portrait'
    )


def _month_page(
    page_id: str,
    template: Template,
    profile: Profile,
    page_size: PageSize,
    year: int,
    month: int,
    first_weekday: int,
    photo: BookPhoto | None,
    marks: Sequence[CalendarMark],
) -> tuple[Page, list[LayoutWarning]]:
    builder = PageBuilder(page_id, template, page_frame(profile, page_size, 'single'))
    warnings: list[LayoutWarning] = []
    if photo is None:
        warnings.append(LayoutWarning('month_without_photo', page_id))
    else:
        builder.add_photo(0, photo)
    builder.add_text(0, month_words(year, month))
    title = builder.texts[-1].box_mm
    texts, shapes = _grid_parts(
        page_id, _MonthGrid(builder, title), year, month, first_weekday, marks
    )
    page = builder.page()
    page = dataclasses.replace(page, texts=(*page.texts, *texts), shapes=tuple(shapes))
    return page, [*builder.warnings, *warnings]


def _cover_page(
    page_id: str,
    template: Template,
    profile: Profile,
    page_size: PageSize,
    title: str,
    period: str,
    photo: BookPhoto | None,
) -> tuple[Page, list[LayoutWarning]]:
    builder = PageBuilder(page_id, template, page_frame(profile, page_size, 'single'))
    if photo is not None:
        builder.add_photo(0, photo)
    words = {'title': title, 'subtitle': period}
    for index, spec in enumerate(template.texts):
        builder.add_text(index, words.get(spec.role))
    return builder.page(), builder.warnings


def layout_calendar(
    year: int,
    start_month: int,
    first_weekday: int | None,
    photos_by_month: Mapping[tuple[int, int], BookPhoto],
    marks: Sequence[CalendarMark],
    profile: Profile,
    page_size: PageSize,
    *,
    title: str,
    cover_photo: BookPhoto | None = None,
    holiday_country: str | None = None,
    templates: Sequence[Template] | None = None,
) -> CalendarLayout:
    """A cover and twelve month pages, from ``start_month`` of ``year`` (into the next year when it is
    not January).

    ``photos_by_month`` is keyed ``(year, month)``; a month without a photo has no slot and a
    ``month_without_photo`` warning. ``first_weekday`` numbers the week's first day as ``calendar`` does
    (0 Monday to 6 Sunday); ``None`` takes the default of ``holiday_country``. Marks of a day beyond
    what its cell holds show as ``+N``.
    """
    if 'calendar' not in profile.kinds:
        msg = f'the profile {profile.profile_id!r} does not print calendars'
        raise ValueError(msg)
    chosen = list(templates if templates is not None else load_templates())
    week = first_weekday_of(holiday_country) if first_weekday is None else first_weekday
    month_template = _month_template(chosen, page_size)
    cover, cover_warnings = _cover_page(
        'page-0001',
        template_by_id(chosen, 'calendar_cover'),
        profile,
        page_size,
        title,
        calendar_period_words(year, start_month),
        cover_photo,
    )
    pages = [cover]
    warnings = list(cover_warnings)
    for k in range(12):
        index = start_month - 1 + k
        y, m = year + index // 12, index % 12 + 1
        page, more = _month_page(
            f'page-{k + 2:04d}',
            month_template,
            profile,
            page_size,
            y,
            m,
            week,
            photos_by_month.get((y, m)),
            marks,
        )
        pages.append(page)
        warnings.extend(more)
    return CalendarLayout(tuple(pages), tuple(warnings))
