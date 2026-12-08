"""Prints, collage and contact sheets (chapter 12, ``INTERFACE.md`` section 6, rules 6 to 8).

Pure arithmetic over photos' stored subjects and a print profile; no picture, no database, no clock. A
print is one page of the size's paper with the photo cropped to it (``frame_to_aspect``, the one crop
rule of slideshows, books and prints); a collage is one page of justified rows; a contact sheet is
the photographer's proof sheet: equal cells, each photo whole, its name and date under it. Every page,
slot and text is the same type a book uses (``print_geometry``), so the export and the screens treat all
kinds alike.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from src.domain.date_words import day_words
from src.domain.memory_timeline import FULL_FRAME
from src.domain.print_calendar import (
    LEADING,
    PagesLayout,
    generated_text,
    points_to_mm,
    template_by_id,
)
from src.domain.print_geometry import (
    PPI_OK,
    Box,
    Page,
    PageFrame,
    PageSize,
    Profile,
    Slot,
    inches,
    page_frame,
    round_box,
)
from src.domain.print_layout import (
    LayoutWarning,
    PageBuilder,
    Placed,
    Template,
    TemplateSlot,
    load_templates,
    resolution_of,
)
from src.domain.print_words import page_number_words


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Sequence

    from src.domain.print_geometry import PrintCatalogue
    from src.domain.print_layout import BookPhoto


@dataclass(frozen=True)
class PrintsLayout(PagesLayout):
    """One page per photo and size, and the pixel target of each page's picture (width, height) at
    300 ppi, in the order of the pages."""

    targets: tuple[tuple[int, int], ...]


def _print_pixels(box: Box) -> tuple[int, int]:
    return (
        round(inches(box[2] - box[0]) * PPI_OK),
        round(inches(box[3] - box[1]) * PPI_OK),
    )


def layout_prints(
    photos: Sequence[BookPhoto],
    catalogue: PrintCatalogue,
    size_ids: Sequence[str],
    border_mm: float,
    *,
    templates: Sequence[Template] | None = None,
) -> PrintsLayout:
    """One page per photo and print size (photos in order, sizes in the order given): the paper of the
    size, portrait or landscape as the photo (a square photo takes portrait), one slot filling it or,
    with ``border_mm``, inset by that much on every side, the crop by ``frame_to_aspect``."""
    if not photos:
        msg = 'a set of prints needs at least one photo'
        raise ValueError(msg)
    sizes = [catalogue.print_size(size_id) for size_id in size_ids]
    base = template_by_id(templates if templates is not None else load_templates(), 'prints_one')
    pages: list[Page] = []
    warnings: list[LayoutWarning] = []
    targets: list[tuple[int, int]] = []
    for photo in photos:
        for size in sizes:
            short, long = sorted((size.width_mm, size.height_mm))
            landscape = photo.subject.aspect > 1.0
            width, height = (long, short) if landscape else (short, long)
            if border_mm < 0 or 2 * border_mm >= short:
                msg = f'a border of {border_mm} mm leaves nothing of a {size.title} print'
                raise ValueError(msg)
            slot = TemplateSlot(
                (
                    border_mm / width,
                    border_mm / height,
                    1 - border_mm / width,
                    1 - border_mm / height,
                )
            )
            template = dataclasses.replace(base, slots=(slot,))
            builder = PageBuilder(
                f'page-{len(pages) + 1:04d}',
                template,
                PageFrame(width, height, 0.0, 0.0, 0.0, 'single'),
            )
            builder.add_photo(0, photo)
            page = builder.page()
            pages.append(page)
            warnings.extend(builder.warnings)
            targets.append(_print_pixels(page.slots[0].box_mm))
    return PrintsLayout(tuple(pages), tuple(warnings), tuple(targets))


# === collage ===

COLLAGE_GAP_MM: Final = 1.0
MAX_CROP: Final = 0.08
"""The most of a photo a collage may crop to close the last gap (section 6, rule 7)."""
_ROW_CANDIDATES: Final = 2
EXACT_MAX: Final = 16
"""Up to this many photos every way to break the rows is tried; above it the dynamic programme decides."""
TARGET_SHARES: Final = (0.8, 0.88, 0.94, 1.0, 1.06, 1.14, 1.24, 1.36)
"""Row heights the dynamic programme aims at, as shares of the height an even split of the page gives."""


@dataclass(frozen=True)
class CollageLayout(PagesLayout):
    """The collage page and the share of the live area its photos cover."""

    coverage: float


def _row_split(
    aspects: Sequence[float], rows: int, width: float, target: float
) -> tuple[float, list[int]] | None:
    """The cheapest way to break ``aspects`` into ``rows`` rows (the dynamic programme of the line breaking
    of Knuth and Plass, 1981, with photos as words): the cost of a row is the squared distance between
    the height it needs to fill ``width`` and ``target``. Returns the cost and the row ends."""
    n = len(aspects)
    prefix = [0.0]
    for a in aspects:
        prefix.append(prefix[-1] + a)
    inf = float('inf')
    best = [[inf] * (n + 1) for _ in range(rows + 1)]
    back = [[0] * (n + 1) for _ in range(rows + 1)]
    best[0][0] = 0.0
    for r in range(1, rows + 1):
        for k in range(r, n - (rows - r) + 1):
            for j in range(r - 1, k):
                if best[r - 1][j] == inf:
                    continue
                height = (width - COLLAGE_GAP_MM * (k - j - 1)) / (prefix[k] - prefix[j])
                cost = best[r - 1][j] + (height - target) ** 2
                if cost < best[r][k]:
                    best[r][k], back[r][k] = cost, j
    if best[rows][n] == inf:
        return None
    ends, k = [], n
    for r in range(rows, 0, -1):
        ends.append(k)
        k = back[r][k]
    return best[rows][n], ends[::-1]


@dataclass(frozen=True)
class _Rows:
    ends: list[int]
    heights: list[float]
    stretch: float
    cost: float

    @property
    def crop(self) -> float:
        """The share of a photo the vertical stretch crops away."""
        return 1.0 - min(self.stretch, 1.0 / self.stretch)

    @property
    def rank(self) -> tuple[float, float, float]:
        """Fillable within ``MAX_CROP`` first, then the least crop, then the programme's cost."""
        return (round(max(self.crop, MAX_CROP), 6), round(self.crop, 6), self.cost)


def _rows_for(
    aspects: Sequence[float], rows: int, width: float, height: float, share: float
) -> _Rows | None:
    avail = height - COLLAGE_GAP_MM * (rows - 1)
    split = _row_split(aspects, rows, width, avail / rows * share)
    if split is None:
        return None
    cost, ends = split
    heights, start = [], 0
    for end in ends:
        count = end - start
        heights.append((width - COLLAGE_GAP_MM * (count - 1)) / sum(aspects[start:end]))
        start = end
    return _Rows(ends, heights, avail / sum(heights), cost)


def _every_breaking(aspects: Sequence[float], width: float, height: float) -> list[_Rows]:
    n = len(aspects)
    prefix = [0.0]
    for a in aspects:
        prefix.append(prefix[-1] + a)
    found = []
    for mask in range(1 << (n - 1)):
        ends = [k for k in range(1, n) if mask >> (k - 1) & 1] + [n]
        heights, start = [], 0
        for end in ends:
            heights.append(
                (width - COLLAGE_GAP_MM * (end - start - 1)) / (prefix[end] - prefix[start])
            )
            start = end
        avail = height - COLLAGE_GAP_MM * (len(ends) - 1)
        found.append(_Rows(ends, heights, avail / sum(heights), float(len(ends))))
    return found


def _best_rows(aspects: Sequence[float], width: float, height: float) -> _Rows:
    """The row breaking that needs the least vertical stretch to fill ``height``: the stretch is what the
    crop of every photo pays. A small set is searched whole; a large one by the dynamic programme, at row
    counts around the one a square-ish tiling would use, each at several target row heights."""
    n = len(aspects)
    if n <= EXACT_MAX:
        return min(_every_breaking(aspects, width, height), key=lambda r: r.rank)
    estimate = height / ((width * height / sum(aspects)) ** 0.5)
    low = min(max(1, math.floor(estimate) - _ROW_CANDIDATES), n)
    high = max(min(n, math.ceil(estimate) + _ROW_CANDIDATES), low)
    found = [
        r
        for count in range(low, high + 1)
        for share in TARGET_SHARES
        if (r := _rows_for(aspects, count, width, height, share))
    ]
    return min(found, key=lambda r: r.rank)


def _place_rows(rows: _Rows, aspects: Sequence[float], frame_box: Box) -> list[Box]:
    """The photo boxes of ``rows`` in the live box: rows stretched by at most ``MAX_CROP`` to the height;
    when that is not enough the block is scaled down (too tall) or left short (too low) and centred."""
    x0, y0, x1, y1 = frame_box
    width, height = x1 - x0, y1 - y0
    stretch = min(max(rows.stretch, 1.0 - MAX_CROP), 1.0 / (1.0 - MAX_CROP))
    shrink = min(1.0, rows.stretch / stretch)
    gaps = COLLAGE_GAP_MM * (len(rows.heights) - 1)
    used = sum(h * stretch * shrink for h in rows.heights) + gaps
    boxes: list[Box] = []
    top, start = y0 + (height - used) / 2, 0
    for end, natural in zip(rows.ends, rows.heights, strict=True):
        widths = [a * natural * shrink for a in aspects[start:end]]
        row_w = sum(widths) + COLLAGE_GAP_MM * (end - start - 1)
        left = x0 + (width - row_w) / 2
        for w in widths:
            boxes.append((left, top, left + w, top + natural * stretch * shrink))
            left += w + COLLAGE_GAP_MM
        top += natural * stretch * shrink + COLLAGE_GAP_MM
        start = end
    return boxes


def layout_collage(
    photos: Sequence[BookPhoto],
    profile: Profile,
    page_size: PageSize,
    *,
    templates: Sequence[Template] | None = None,
) -> CollageLayout:
    """One page of justified rows (the layout of Flickr's justified view and of Google Photos' web
    gallery, a line-breaking problem solved by dynamic programming): the photos in order, each row scaled
    to the live width, the rows scaled together to the live height. A photo is never stretched; a crop of
    at most ``MAX_CROP`` of it closes the last gap, and when the rows cannot be made to fit within it the
    block is scaled and centred instead, so coverage is lower but no photo is distorted or cut more."""
    if 'collage' not in profile.kinds:
        msg = f'the profile {profile.profile_id!r} does not print a collage'
        raise ValueError(msg)
    if not photos:
        msg = 'a collage needs at least one photo'
        raise ValueError(msg)
    base = template_by_id(templates if templates is not None else load_templates(), 'collage_page')
    frame = page_frame(profile, page_size, 'single')
    x0, y0, x1, y1 = frame.safe_box
    width, height = x1 - x0, y1 - y0
    aspects = [p.subject.aspect for p in photos]
    boxes = _place_rows(_best_rows(aspects, width, height), aspects, frame.safe_box)
    slots = tuple(
        TemplateSlot(
            (
                max((b[0] - x0) / width, 0.0),
                max((b[1] - y0) / height, 0.0),
                min((b[2] - x0) / width, 1.0),
                min((b[3] - y0) / height, 1.0),
            )
        )
        for b in boxes
    )
    builder = PageBuilder(
        'page-0001', dataclasses.replace(base, slots=slots), frame, crop_limit=MAX_CROP
    )
    for index, photo in enumerate(photos):
        builder.add_photo(index, photo)
    page = builder.page()
    covered = sum((s.box_mm[2] - s.box_mm[0]) * (s.box_mm[3] - s.box_mm[1]) for s in page.slots)
    return CollageLayout((page,), tuple(builder.warnings), covered / (width * height))


# === contact sheet ===

MIN_COLUMNS: Final = 3
MAX_COLUMNS: Final = 8
SHEET_GAP_MM: Final = 3.0
SHEET_TEXT_PT: Final = 7.0
CELL_ASPECT: Final = 0.75
"""The height of a cell's picture area over its width that sets how many rows a page holds."""


def _check_parallel(
    values: Sequence[object] | None, photos: Sequence[BookPhoto], what: str
) -> None:
    if values is not None and len(values) != len(photos):
        msg = f'{len(values)} {what} for {len(photos)} photos'
        raise ValueError(msg)


@dataclass(frozen=True)
class _Cells:
    """The grid of a sheet page: where each cell's picture area lies."""

    columns: int
    rows: int
    cell_w: float
    picture_h: float
    text_h: float
    line_h: float
    gap: float
    left: float
    top: float

    def picture(self, index: int, used: int) -> Box:
        """The picture area of the ``index``-th photo of a page that fills ``used`` rows of the grid: full rows
        of ``columns`` from the top left, the cells as on a full page. The rows of a page of ``used`` rows are
        spread down the grid so the last one ends where a full page's does; ``used`` equal to ``rows`` is the
        grid itself."""
        row, col = divmod(index, self.columns)
        pitch = self.picture_h + self.text_h + self.gap
        if 1 < used < self.rows:
            pitch *= (self.rows - 1) / (used - 1)
        x = self.left + col * (self.cell_w + self.gap)
        y = self.top + row * pitch
        return (x, y, x + self.cell_w, y + self.picture_h)


def _cells(builder: PageBuilder, columns: int, text_lines: int, header_bottom: float) -> _Cells:
    x0, _y0, x1, y1 = builder.frame.safe_box
    scale = builder.scale
    gap = SHEET_GAP_MM * scale
    cell_w = (x1 - x0 - gap * (columns - 1)) / columns
    line_h = points_to_mm(SHEET_TEXT_PT * scale) * LEADING
    text_h = text_lines * line_h + (gap / 2 if text_lines else 0.0)
    top = header_bottom + gap
    pitch = cell_w * CELL_ASPECT + text_h + gap
    rows = max(1, round((y1 - top + gap) / pitch))
    picture_h = (y1 - top - gap * (rows - 1)) / rows - text_h
    return _Cells(columns, rows, cell_w, picture_h, text_h, line_h, gap, x0, top)


def _page_sizes(count: int, per_page: int) -> list[int]:
    """How many photos each sheet holds: full sheets, and the last two share what is left between
    them (the photos of one full sheet and the remainder), so the last sheet is never a few thumbnails
    on an empty page."""
    pages = math.ceil(count / per_page)
    if pages < 2:
        return [count]
    rest = count - per_page * (pages - 2)
    return [per_page] * (pages - 2) + [math.ceil(rest / 2), rest // 2]


def layout_contact_sheet(
    photos: Sequence[BookPhoto],
    profile: Profile,
    page_size: PageSize,
    columns: int,
    file_names: Sequence[str | None] | None,
    dates: Sequence[dt.date | None] | None,
    *,
    title: str,
    templates: Sequence[Template] | None = None,
) -> PagesLayout:
    """The photographer's proof sheet: ``columns`` equal cells per row, as many rows as fill the live
    height under the header, each photo whole in its cell with its file name and capture date under it
    (a ``None`` list leaves that text out of every cell; a ``None`` entry leaves it out of one), and a
    header with ``title`` and the page number. Photos in order, page after page; the last two pages share what
    is left, hold full rows from the top left with a short last row, and spread those rows down the page."""
    if 'contact_sheet' not in profile.kinds:
        msg = f'the profile {profile.profile_id!r} does not print a contact sheet'
        raise ValueError(msg)
    if not MIN_COLUMNS <= columns <= MAX_COLUMNS:
        msg = f'a contact sheet has {MIN_COLUMNS} to {MAX_COLUMNS} columns, not {columns}'
        raise ValueError(msg)
    if not photos:
        msg = 'a contact sheet needs at least one photo'
        raise ValueError(msg)
    _check_parallel(file_names, photos, 'file names')
    _check_parallel(dates, photos, 'dates')
    base = template_by_id(templates if templates is not None else load_templates(), 'sheet_page')
    frame = page_frame(profile, page_size, 'single')
    probe = PageBuilder('probe', base, frame)
    header_bottom = max(frame.live_box(t.box)[3] for t in base.texts)
    cells = _cells(probe, columns, (file_names is not None) + (dates is not None), header_bottom)
    per_page = columns * cells.rows
    sizes = _page_sizes(len(photos), per_page)
    total = len(sizes)
    pages = []
    first = 0
    for number, size in enumerate(sizes, start=1):
        builder = PageBuilder(f'page-{number:04d}', base, frame)
        builder.add_text(0, title)
        builder.add_text(1, page_number_words(number, total))
        used = math.ceil(size / columns) if total > 1 else cells.rows
        for local, index in enumerate(range(first, first + size)):
            _add_cell(builder, cells, (local, used), photos[index], index, file_names, dates)
        first += size
        pages.append(builder.page())
    return PagesLayout(tuple(pages), ())


def _add_cell(
    builder: PageBuilder,
    cells: _Cells,
    place: tuple[int, int],
    photo: BookPhoto,
    index: int,
    file_names: Sequence[str | None] | None,
    dates: Sequence[dt.date | None] | None,
) -> None:
    local, used = place
    box = round_box(cells.picture(local, used))
    ppi, level, asked = resolution_of(photo, Placed(box, FULL_FRAME, 'whole', 0.0))
    builder.slots.append(
        Slot(
            f'{builder.page_id}-s{local}',
            box,
            photo.photo_key,
            FULL_FRAME,
            'whole',
            False,
            ppi,
            level,
            asked,
        )
    )
    lines: list[tuple[str, str | None]] = []
    if file_names is not None:
        lines.append(('file_name', file_names[index]))
    if dates is not None:
        day = dates[index]
        lines.append(('date', None if day is None else day_words(day)))
    line_h = cells.line_h
    for line, (role, text) in enumerate(lines):
        if not text:
            continue
        y = box[3] + cells.gap / 4 + line * line_h
        builder.texts.append(
            generated_text(
                f'{builder.page_id}-{role}{local}',
                role,
                text,
                (box[0], y, box[2], y + line_h),
                SHEET_TEXT_PT * builder.scale,
                align='centre',
            )
        )
