"""Print geometry (chapter 12, ``INTERFACE.md`` sections 3 to 6): profiles, page frames, the crop ladder
and the resolution levels. Pure arithmetic; no picture, no database, no clock.

Every length is millimetres from the top-left corner of the trim box (the finished page); bleed lies at
negative coordinates or beyond the trim size. Boxes are ``(x0, y0, x1, y1)``. A length is rounded to
0.01 mm at the edge of a module (``round_mm``), never inside a calculation.

A profile is what a print shop asks of the file (``examples/print/profiles.json``, figures read from the
shops' pages and dated). The page frame follows the practice of every book PDF a shop takes: the trim
box is the finished page, the bleed is the extra a picture runs past the trim so a cutting error shows no
white edge, the safe area is where text and faces must stay, and the gutter is the extra margin on the
inner side that the binding hides.

The print crop ladder asks the engine for a long side from a fixed list (``LADDER``), so a print never
asks a size a slideshow asks (``crop_max_side``) and the derived store holds few distinct files. A crop is
never enlarged by the engine, so the resolution of a slot is read from the crop's own pixels.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

from src.domain.derived_keys import MAX_CUT_MAX_SIDE


if TYPE_CHECKING:
    from collections.abc import Mapping

    from src.domain.memory_timeline import Rect


Box = tuple[float, float, float, float]
Side = Literal['left', 'right', 'single']
Level = Literal['ok', 'soft', 'low']
Fit = Literal['fill', 'whole']

PRINT_KINDS: Final = ('book', 'calendar', 'prints', 'collage', 'contact_sheet')
STANDARDS: Final = ('pdf_x4', 'pdf_plain')
COVER_PAGES: Final = ('none', 'first_last')
FIRST_PAGE_SIDES: Final = ('right', 'any')

MM_PER_INCH: Final = 25.4
PPI_OK: Final = 300
"""The shops' figure: a slot at or above it prints sharp."""
PPI_SOFT: Final = 150
"""From here up to ``PPI_OK`` a slot may look soft; below it, too small to print sharp."""
PPI_TOLERANCE: Final = 0.01
"""A ppi this close under a threshold reads as the threshold (float rounding of ``ceil(inches * 300)``)."""
LADDER: Final = (
    600,
    900,
    1200,
    1500,
    1800,
    2100,
    2400,
    3000,
    3600,
    4200,
    4800,
    6000,
    7200,
    MAX_CUT_MAX_SIDE,
)
"""The long sides a print asks of the engine's crop cut (the top is the engine's cap)."""
EDGE_TOLERANCE_MM: Final = 0.01
"""A box this close to a trim edge touches it."""
_ROUND_MM: Final = 2


def inches(mm: float) -> float:
    """``mm`` in inches."""
    return mm / MM_PER_INCH


def to_mm(inch: float) -> float:
    """``inch`` in millimetres."""
    return inch * MM_PER_INCH


def round_mm(value: float) -> float:
    """``value`` rounded to 0.01 mm."""
    return round(value, _ROUND_MM) + 0.0


def round_box(box: Box) -> Box:
    """Each side of ``box`` rounded to 0.01 mm."""
    return (round_mm(box[0]), round_mm(box[1]), round_mm(box[2]), round_mm(box[3]))


def ppi_of(pixels: float, slot_inches: float) -> float:
    """Pixels per inch of ``pixels`` along a side that is ``slot_inches`` long on paper."""
    if slot_inches <= 0:
        msg = f'a slot side of {slot_inches} inches has no resolution'
        raise ValueError(msg)
    return pixels / slot_inches


def level_of(ppi: float) -> Level:
    """``ok`` at 300 ppi or more, ``soft`` from 150, else ``low`` (section 6, rule 4)."""
    if ppi >= PPI_OK - PPI_TOLERANCE:
        return 'ok'
    return 'soft' if ppi >= PPI_SOFT - PPI_TOLERANCE else 'low'


def ladder_side(px_needed: int, crop_long_side_px: int) -> int:
    """The long side to ask of the engine: the lowest rung that holds what the slot needs at 300 ppi
    (``px_needed``) or, when the crop holds fewer pixels (the photo's pixels times the crop's fraction),
    all of the crop's own pixels (the engine never enlarges)."""
    target = min(px_needed, crop_long_side_px)
    return next((rung for rung in LADDER if rung >= target), LADDER[-1])


def exact_side(px_needed: int, crop_long_side_px: int) -> int:
    """The long side to ask of the engine for a print file: exactly what the print needs at 300 ppi
    (``px_needed``), or all of the crop's own pixels when it holds fewer; at most the engine's cap. A print
    file's pixels are its size in inches times 300 (the shops' figure), so it is never rounded up to a rung."""
    return max(1, min(px_needed, crop_long_side_px, LADDER[-1]))


class PrintCatalogueError(ValueError):
    """``examples/print/profiles.json`` (or a document read like it) is not valid."""


@dataclass(frozen=True)
class PageSize:
    """A finished page size of a book, calendar, collage or sheet."""

    page_size_id: str
    title: str
    width_mm: float
    height_mm: float


@dataclass(frozen=True)
class PrintSize:
    """A print size of the ``prints`` kind."""

    print_size_id: str
    title: str
    width_mm: float
    height_mm: float


@dataclass(frozen=True)
class Profile:
    """What a print shop (or an office printer) asks of the file; the figures are read from its page."""

    profile_id: str
    title: str
    description: str
    kinds: tuple[str, ...]
    standard: str
    bleed_mm: float
    safe_mm: float
    gutter_mm: float
    page_size_ids: tuple[str, ...]
    min_pages: int
    max_pages: int
    page_step: int
    cover_pages: str
    first_page_side: str
    source_url: str | None
    checked_on: str | None

    def page_count_ok(self, pages: int) -> bool:
        """Whether a book of ``pages`` pages is inside the range and on the step."""
        return (
            self.min_pages <= pages <= self.max_pages
            and (pages - self.min_pages) % self.page_step == 0
        )


@dataclass(frozen=True)
class PrintCatalogue:
    """The profiles, the page sizes and the print sizes of the file."""

    profiles: tuple[Profile, ...]
    page_sizes: tuple[PageSize, ...]
    print_sizes: tuple[PrintSize, ...]

    def profile(self, profile_id: str) -> Profile:
        """The profile named ``profile_id``."""
        for p in self.profiles:
            if p.profile_id == profile_id:
                return p
        msg = f'no print profile {profile_id!r}'
        raise PrintCatalogueError(msg)

    def page_size(self, page_size_id: str) -> PageSize:
        """The page size named ``page_size_id``."""
        for s in self.page_sizes:
            if s.page_size_id == page_size_id:
                return s
        msg = f'no page size {page_size_id!r}'
        raise PrintCatalogueError(msg)

    def print_size(self, print_size_id: str) -> PrintSize:
        """The print size named ``print_size_id``."""
        for s in self.print_sizes:
            if s.print_size_id == print_size_id:
                return s
        msg = f'no print size {print_size_id!r}'
        raise PrintCatalogueError(msg)


@dataclass(frozen=True)
class PageFrame:
    """The boxes of one page: trim, bleed, the safe area and the side it lies on."""

    trim_w_mm: float
    trim_h_mm: float
    bleed_mm: float
    safe_mm: float
    gutter_mm: float
    side: Side

    @property
    def trim_box(self) -> Box:
        return (0.0, 0.0, self.trim_w_mm, self.trim_h_mm)

    @property
    def bleed_box(self) -> Box:
        b = self.bleed_mm
        return (-b, -b, self.trim_w_mm + b, self.trim_h_mm + b)

    @property
    def safe_box(self) -> Box:
        """Where text and faces stay: the trim minus the safe margin on every side, minus the gutter on
        the inner side (the left of a right page, the right of a left page)."""
        left = self.safe_mm + (self.gutter_mm if self.side == 'right' else 0.0)
        right = self.safe_mm + (self.gutter_mm if self.side == 'left' else 0.0)
        return (
            round_mm(left),
            round_mm(self.safe_mm),
            round_mm(self.trim_w_mm - right),
            round_mm(self.trim_h_mm - self.safe_mm),
        )

    def live_box(self, fractions: Rect) -> Box:
        """A template's box (fractions of the live area, which is the safe box) in millimetres."""
        x0, y0, x1, y1 = self.safe_box
        w, h = x1 - x0, y1 - y0
        return (
            x0 + fractions[0] * w,
            y0 + fractions[1] * h,
            x0 + fractions[2] * w,
            y0 + fractions[3] * h,
        )

    def grow_into_bleed(self, box: Box) -> Box:
        """``box`` with every side that touches a trim edge moved out by the bleed."""
        b = self.bleed_mm
        if b == 0.0:
            return box
        near = EDGE_TOLERANCE_MM
        x0, y0, x1, y1 = box
        return (
            -b if x0 <= near else x0,
            -b if y0 <= near else y0,
            self.trim_w_mm + b if x1 >= self.trim_w_mm - near else x1,
            self.trim_h_mm + b if y1 >= self.trim_h_mm - near else y1,
        )


def page_frame(profile: Profile, page_size: PageSize, side: Side) -> PageFrame:
    """The frame of a page of ``page_size`` under ``profile``; a ``single`` page has no gutter."""
    return PageFrame(
        trim_w_mm=page_size.width_mm,
        trim_h_mm=page_size.height_mm,
        bleed_mm=profile.bleed_mm,
        safe_mm=profile.safe_mm,
        gutter_mm=profile.gutter_mm if side != 'single' else 0.0,
        side=side,
    )


def book_page_side(profile: Profile, index: int, n_pages: int) -> Side:
    """The side of page ``index`` (1-based) of a book of ``n_pages``: the covers of a ``first_last``
    profile are single; the first content page is on the right and the pages alternate when the profile
    says so (or has a gutter to put on the inner side); otherwise every page is single."""
    if profile.cover_pages == 'first_last' and index in (1, n_pages):
        return 'single'
    if profile.first_page_side != 'right' and profile.gutter_mm == 0.0:
        return 'single'
    first = 2 if profile.cover_pages == 'first_last' else 1
    return 'right' if (index - first) % 2 == 0 else 'left'


@dataclass(frozen=True)
class Slot:
    """A photo box of a page: where it lies, what part of the photo it shows and its print resolution."""

    slot_id: str
    box_mm: Box
    photo_key: int
    crop: Rect
    fit: Fit
    locked: bool
    ppi: float
    ppi_level: Level
    ladder_px: int
    """The long side asked of the engine's crop cut (a rung of ``LADDER``)."""


@dataclass(frozen=True)
class TextBox:
    """A text of a page."""

    text_id: str
    role: str
    text: str
    box_mm: Box
    size_pt: float
    min_size_pt: float
    font: str
    align: str
    colour: str
    editable: bool
    max_chars: int


@dataclass(frozen=True)
class Shape:
    """A rectangle of a page (a calendar grid line, a page colour); opaque, no alpha."""

    box_mm: Box
    fill: str | None
    stroke: str | None
    stroke_pt: float


@dataclass(frozen=True)
class Page:
    """One page of a document: its frame, its slots, its texts and its shapes."""

    page_id: str
    role: str
    template_id: str
    frame: PageFrame
    slots: tuple[Slot, ...] = ()
    texts: tuple[TextBox, ...] = ()
    shapes: tuple[Shape, ...] = ()


_FILE: Final = Path(__file__).resolve().parents[2] / 'examples' / 'print' / 'profiles.json'
_TOP_KEYS: Final = frozenset({'comment', 'page_sizes', 'print_sizes', 'profiles'})
_SIZE_KEYS: Final = frozenset({'title', 'width_mm', 'height_mm'})
_PROFILE_KEYS: Final = frozenset(
    {
        'profile_id', 'title', 'description', 'kinds', 'standard', 'bleed_mm', 'safe_mm', 'gutter_mm',
        'page_size_ids', 'min_pages', 'max_pages', 'page_step', 'cover_pages', 'first_page_side',
        'source_url', 'checked_on',
    }
)  # fmt: skip


def _keys(obj: object, allowed: frozenset[str], where: str) -> Mapping[str, Any]:
    if not isinstance(obj, dict):
        msg = f'{where} must be an object'
        raise PrintCatalogueError(msg)
    for key in obj:
        if key not in allowed:
            msg = f'{where} has the unknown key {key!r}'
            raise PrintCatalogueError(msg)
    for key in allowed:
        if key not in obj and key != 'comment':
            msg = f'{where} lacks the key {key!r}'
            raise PrintCatalogueError(msg)
    return obj


def _text(obj: Mapping[str, Any], key: str, where: str) -> str:
    value = obj[key]
    if not isinstance(value, str) or not value:
        msg = f'{where}: {key} must be a non-empty text'
        raise PrintCatalogueError(msg)
    return value


def _optional_text(obj: Mapping[str, Any], key: str, where: str) -> str | None:
    return None if obj[key] is None else _text(obj, key, where)


def _number(obj: Mapping[str, Any], key: str, where: str, *, positive: bool) -> float:
    value = obj[key]
    ok = isinstance(value, int | float) and not isinstance(value, bool)
    if not ok or value < 0 or (positive and value == 0):
        msg = f'{where}: {key} must be a {"positive" if positive else "non-negative"} number'
        raise PrintCatalogueError(msg)
    return float(value)


def _count(obj: Mapping[str, Any], key: str, where: str) -> int:
    value = obj[key]
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        msg = f'{where}: {key} must be a whole number from 1'
        raise PrintCatalogueError(msg)
    return value


def _choice(obj: Mapping[str, Any], key: str, allowed: tuple[str, ...], where: str) -> str:
    value = obj[key]
    if value not in allowed:
        msg = f'{where}: {key} must be one of {", ".join(allowed)}, not {value!r}'
        raise PrintCatalogueError(msg)
    return str(value)


def _unique(ids: list[str], what: str) -> None:
    for one in ids:
        if ids.count(one) > 1:
            msg = f'{what} {one!r} is listed twice'
            raise PrintCatalogueError(msg)


def _sizes(raw: object, id_key: str, what: str) -> list[tuple[str, str, float, float]]:
    if not isinstance(raw, list):
        msg = f'{what} must be a list'
        raise PrintCatalogueError(msg)
    out = []
    for item in raw:
        body = _keys(item, _SIZE_KEYS | {id_key}, what)
        where = f'{what} {body[id_key]!r}'
        out.append(
            (
                _text(body, id_key, where),
                _text(body, 'title', where),
                _number(body, 'width_mm', where, positive=True),
                _number(body, 'height_mm', where, positive=True),
            )
        )
    _unique([o[0] for o in out], what)
    return out


def _profile(item: object, page_size_ids: frozenset[str]) -> Profile:
    body = _keys(item, _PROFILE_KEYS, 'a profile')
    pid = _text(body, 'profile_id', 'a profile')
    where = f'profile {pid!r}'
    kinds = body['kinds']
    sizes = body['page_size_ids']
    if not isinstance(kinds, list) or not kinds or any(k not in PRINT_KINDS for k in kinds):
        msg = f'{where}: kinds must be a list of {", ".join(PRINT_KINDS)}'
        raise PrintCatalogueError(msg)
    if not isinstance(sizes, list) or not sizes:
        msg = f'{where}: page_size_ids must be a non-empty list'
        raise PrintCatalogueError(msg)
    for size_id in sizes:
        if size_id not in page_size_ids:
            msg = f'{where}: page size {size_id!r} is not in page_sizes'
            raise PrintCatalogueError(msg)
    profile = Profile(
        profile_id=pid,
        title=_text(body, 'title', where),
        description=_text(body, 'description', where),
        kinds=tuple(kinds),
        standard=_choice(body, 'standard', STANDARDS, where),
        bleed_mm=_number(body, 'bleed_mm', where, positive=False),
        safe_mm=_number(body, 'safe_mm', where, positive=False),
        gutter_mm=_number(body, 'gutter_mm', where, positive=False),
        page_size_ids=tuple(sizes),
        min_pages=_count(body, 'min_pages', where),
        max_pages=_count(body, 'max_pages', where),
        page_step=_count(body, 'page_step', where),
        cover_pages=_choice(body, 'cover_pages', COVER_PAGES, where),
        first_page_side=_choice(body, 'first_page_side', FIRST_PAGE_SIDES, where),
        source_url=_optional_text(body, 'source_url', where),
        checked_on=_optional_text(body, 'checked_on', where),
    )
    if profile.min_pages > profile.max_pages:
        msg = f'{where}: min_pages {profile.min_pages} is above max_pages {profile.max_pages}'
        raise PrintCatalogueError(msg)
    if (profile.source_url is None) != (profile.checked_on is None):
        msg = f'{where}: source_url and checked_on are both set or both null'
        raise PrintCatalogueError(msg)
    return profile


def parse_catalogue(raw: object) -> PrintCatalogue:
    """The catalogue of a parsed profiles file; any key the file does not name, any key it lacks and
    any value out of range is an error that names it."""
    body = _keys(raw, _TOP_KEYS, 'the profiles file')
    page_sizes = tuple(
        PageSize(*s) for s in _sizes(body['page_sizes'], 'page_size_id', 'page size')
    )
    print_sizes = tuple(
        PrintSize(*s) for s in _sizes(body['print_sizes'], 'print_size_id', 'print size')
    )
    known = frozenset(s.page_size_id for s in page_sizes)
    items = body['profiles']
    if not isinstance(items, list):
        msg = 'profiles must be a list'
        raise PrintCatalogueError(msg)
    profiles = tuple(_profile(item, known) for item in items)
    _unique([p.profile_id for p in profiles], 'profile')
    return PrintCatalogue(profiles=profiles, page_sizes=page_sizes, print_sizes=print_sizes)


def read_catalogue_file() -> dict[str, Any]:
    """The parsed ``examples/print/profiles.json``."""
    raw = json.loads(_FILE.read_text(encoding='utf-8'))
    if not isinstance(raw, dict):
        msg = 'the profiles file must be an object'
        raise PrintCatalogueError(msg)
    return raw


@cache
def load_catalogue() -> PrintCatalogue:
    """The profiles, page sizes and print sizes of ``examples/print/profiles.json``."""
    return parse_catalogue(read_catalogue_file())


def px_needed(slot_box_mm: Box) -> int:
    """The pixels the long side of a slot holds at ``PPI_OK``."""
    long_mm = max(slot_box_mm[2] - slot_box_mm[0], slot_box_mm[3] - slot_box_mm[1])
    return math.ceil(inches(long_mm) * PPI_OK - 1e-6)
