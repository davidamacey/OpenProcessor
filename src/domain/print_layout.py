"""Book layout (chapter 12, ``INTERFACE.md`` section 6): templates as data and the page programme.

Pure arithmetic over an ordered list of photos (each with its pixel size, its subject boxes, an optional
chapter and caption) and a print profile; no picture, no database, no clock.

Method (no maintained library lays out photo-book pages): a library of page templates whose slots have
fixed aspect ratios, a template chosen per page by the number of photos on it, as commercial book makers
and HP's work describe (C. B. Atkins, "Blocked Recursive Image Composition", ACM Multimedia 2008;
S. Sandhaus, A. Thieme and S. Boll, "Processes of photo book production", Multimedia Systems 14, 2008),
and an order-keeping assignment of photos to pages solved by dynamic programming over the sequence, the
shape of the line breaking of D. E. Knuth and M. F. Plass ("Breaking paragraphs into lines", Software:
Practice and Experience 11, 1981): the photos are the words, a page is a line, and the cost of a page is
the area its crops throw away plus a fixed cost per page and a cost for repeating the page before.

``BookPlanner`` is the dynamic programme. Its state is (photos laid out, pages used); at each state it
keeps the two cheapest ways in with different last templates, which is exactly what the repeat cost needs.
The page count is free until it falls outside the profile's range and step; then the programme runs again
with the nearest valid count fixed.

Crops come from ``frame_to_aspect`` (the slideshow's framing rule); a slot that runs into the bleed is
framed so every grown face lies in the safe area, and a slot no crop of its shape can frame shows the
photo whole.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from src.domain.framing import (
    ASPECT_TOLERANCE,
    animals_clipped,
    frame_cut,
    frame_to_aspect,
    grow_face,
)
from src.domain.memory_scoring import UNMEASURED
from src.domain.memory_timeline import FULL_FRAME
from src.domain.print_geometry import (
    PPI_OK,
    PRINT_KINDS,
    Box,
    Fit,
    Level,
    Page,
    PageFrame,
    Profile,
    Slot,
    TextBox,
    book_page_side,
    inches,
    ladder_side,
    level_of,
    page_frame,
    ppi_of,
    round_box,
)
from src.domain.print_words import chapter_summary, too_few_photos, too_many_photos


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from src.domain.framing import PhotoSubject
    from src.domain.memory_timeline import Rect
    from src.domain.print_geometry import PageSize


PAGE_COST: Final = 0.5
"""A fixed cost per page, so the book does not grow without need."""
REPEAT_COST: Final = 0.15
"""The cost of using the template of the page before."""
WHOLE_PENALTY: Final = 3.0
"""Added to the empty share of a slot that shows its photo whole: more than a page costs, so a photo that
no slot shape can fill gets a page whose template matches it before it is left on a white matte."""
WHOLE_EMPTY_FULL: Final = 0.25
"""A photo shown whole only because its animal would be clipped (a crop of the slot's shape exists) is charged
``WHOLE_PENALTY`` in proportion to the empty share of its slot up to this share, and all of it beyond: a slot
shaped like the photo (a thin matte) is cheap and a slot of another shape is dear, so the programme matches
such a photo to a slot that suits it instead of leaving it a white gap in a grid (a guess; the chapter 12
gate counts the pages the judges call a white gap). A photo shown whole because a face does not fit any
crop keeps the full charge."""
ANIMAL_CUT_COST: Final = 1.0
"""Added to a crop's waste for each animal box it clips by no more than ``ANIMAL_LOST_MAX`` (a tail, an
ear): a page costs 0.5, so a slot shape that holds the pet whole is preferred to one that clips it."""
ANIMAL_LOST_MAX: Final = 0.1
"""The most of an animal box a crop may leave out. The stored data holds no head or eye box for a pet, so a
head can be anywhere in its box; a crop that leaves out more than this tenth (a guess: a head is a larger
share of a close-up's box than a tail or a hoof is) is not used, and the photo is shown whole in that slot.
The chapter 12 gate checks it: no animal page rated cut, and few pages shown whole."""
FRAME_CUT_LOST_MAX: Final = 0.02
"""The same limit for an animal box the photo's own frame already cuts (it runs to the photo's edge, so the
animal goes on past it: a close-up's trunk or tusk, its detector box a clipped one): a crop that trims that
box again shows more of the cut, so it may leave out only this sliver. The w14 elephant close-up lost a 5.7%
strip with a tusk tip to a slot a little wider than the photo."""
NEUTRAL_SHARPNESS: Final = UNMEASURED
"""What a photo never measured has: it is neither blamed nor praised. On the default blur limit it is a
sharpness of 120 (``0.5 x SHARP_SPAN x blur limit``), below which 3 in 100 real photos fall, as 60 did on the
2048 px scale (``docs/research/sharpness_thresholds.md``)."""
SOFT_COST: Final = 6.0
"""Per share of the page a photo below ``NEUTRAL_SHARPNESS`` fills, times how far below it is, doubled: a
fully blurred photo on a whole page costs this much. A guess from the layout tests: at 3 a photo of stored
sharpness 0.3 still kept a half page; at 6 it goes to a small slot and a photo of 0.4 keeps its slot. The
gate checks it by the pages the judges call weak."""
RESOLUTION_COST: Final = 3.0
"""Per share of the page a slot fills, times the share of ``PPI_OK`` it falls short of: a photo too small
for a big slot costs this much on a whole page, so it goes to a slot it can fill."""
FRAME_CUT_COST: Final = 3.0
"""Per share of the page a photo fills whose own frame cuts a face or an animal (``frame_cut``): the same
as a fully blurred one, so such a photo goes to a small slot beside clean photos. A crop that leaves the cut
subject out (``frame_to_aspect`` with ``drop_cuts``) is not charged. A guess; the gate counts
the pages whose cut face is the original frame's (6 of the 8 fair pages of w13)."""
UNUSED_COST: Final = 3.0
"""Per whole page of live area that a page of several photos leaves empty because no slot reaches it (the band
above and below a one-row template), the same as a fully blurred photo on a whole page. Three tall photos
in the middle band cost 1.2 more than on a grid or two to a page, where a crop of a third of each photo is
cheaper. A guess; the gate counts the pages the judges call unbalanced (w23: three tall photos in a band)."""
MAX_PER_PAGE: Final = 4
SAFE_TEXT_MIN_PT_SCALE_MM: Final = 210.0
"""Template font sizes are for a page this wide; they scale with the page's short side."""

PAGE_ROLES: Final = ('cover', 'title', 'chapter', 'photos', 'month', 'sheet', 'back')
TEXT_ROLES: Final = (
    'title', 'subtitle', 'chapter', 'caption', 'date', 'place', 'month', 'weekday', 'day', 'holiday',
    'birthday', 'file_name', 'page_number',
)  # fmt: skip
FONTS: Final = ('sans', 'sans_bold', 'serif')
ALIGNS: Final = ('left', 'centre', 'right')
TRIM_SIDES: Final = ('left', 'top', 'right', 'bottom')
DEFAULT_TEXT_COLOUR: Final = '#222222'
_EDGE: Final = 1e-6


class PrintLayoutError(ValueError):
    """A layout the profile cannot hold: ``code`` is the refusal's name, ``sentence`` the served words."""

    def __init__(self, code: str, sentence: str) -> None:
        super().__init__(sentence)
        self.code = code
        self.sentence = sentence


class PrintTemplateError(ValueError):
    """``examples/print/templates.json`` is not valid."""


@dataclass(frozen=True)
class TemplateSlot:
    """A photo box of a template, as fractions of the live area; ``to_trim`` names the sides that run to
    the trim edge (and into the bleed)."""

    box: Rect
    to_trim: frozenset[str] = frozenset()


@dataclass(frozen=True)
class TemplateText:
    """A text box of a template, as fractions of the live area."""

    role: str
    box: Rect
    max_chars: int
    size_pt: float
    min_size_pt: float
    font: str
    align: str
    colour: str = DEFAULT_TEXT_COLOUR
    alt_box: Rect | None = None
    for_slot: int | None = None


@dataclass(frozen=True)
class Template:
    """One page template."""

    template_id: str
    kind: str
    role: str
    title: str
    slots: tuple[TemplateSlot, ...]
    texts: tuple[TemplateText, ...]

    @property
    def n_photos(self) -> int:
        return len(self.slots)

    @property
    def unused_share(self) -> float:
        """The share of the live area outside the box that holds every slot: the band a one-row template
        leaves above and below. The gaps between slots are not counted, and a page of one photo is a matte
        (its caption line is not empty space), so it has none."""
        if len(self.slots) < 2:
            return 0.0
        boxes = [slot.box for slot in self.slots]
        reach = (max(b[2] for b in boxes) - min(b[0] for b in boxes)) * (
            max(b[3] for b in boxes) - min(b[1] for b in boxes)
        )
        return max(0.0, round(1.0 - reach, 9))


@dataclass(frozen=True)
class Chapter:
    """A chapter of a memory: its photos are consecutive and start a new page after a chapter page."""

    index: int
    title: str
    caption: str | None = None


@dataclass(frozen=True)
class BookPhoto:
    """A photo of the book: its stored subject (pixel size and boxes), its chapter and its caption."""

    photo_key: int
    subject: PhotoSubject
    chapter: Chapter | None = None
    caption: str | None = None
    sharpness: float = NEUTRAL_SHARPNESS
    """The photo's stored sharpness quality, 0 to 1 (``sharpness_quality``); a photo never measured is neutral."""
    place: str | None = None
    """The town it was taken in, when the library has one: a chapter page names the towns of its photos."""


@dataclass(frozen=True)
class BookOptions:
    """The words of the book and the cover photo (the first photo when ``None``)."""

    title: str
    subtitle: str | None = None
    period: str | None = None
    captions: bool = True
    cover_photo: BookPhoto | None = None


@dataclass(frozen=True)
class LayoutWarning:
    """Something the layout did that the person may want to see; ``code`` keys ``WARNING_WORDS``."""

    code: str
    page_id: str | None = None
    slot_id: str | None = None


@dataclass(frozen=True)
class BookLayout:
    """The pages of a book, the warnings and the programme's total cost."""

    pages: tuple[Page, ...]
    warnings: tuple[LayoutWarning, ...]
    cost: float


# --- templates as data ----------------------------------------------------------------------

_FILE: Final = Path(__file__).resolve().parents[2] / 'examples' / 'print' / 'templates.json'
_TEMPLATE_KEYS: Final = frozenset({'template_id', 'kind', 'role', 'title', 'slots', 'texts'})
_SLOT_KEYS: Final = frozenset({'box', 'to_trim'})
_TEXT_REQUIRED: Final = frozenset(
    {'role', 'box', 'max_chars', 'size_pt', 'min_size_pt', 'font', 'align'}
)
_TEXT_KEYS: Final = _TEXT_REQUIRED | {'colour', 'alt_box', 'for_slot'}


def _check_keys(
    obj: object, required: frozenset[str], allowed: frozenset[str], where: str
) -> dict[str, Any]:
    if not isinstance(obj, dict):
        msg = f'{where} must be an object'
        raise PrintTemplateError(msg)
    for key in obj:
        if key not in allowed:
            msg = f'{where} has the unknown key {key!r}'
            raise PrintTemplateError(msg)
    for key in required:
        if key not in obj:
            msg = f'{where} lacks the key {key!r}'
            raise PrintTemplateError(msg)
    return obj


def _rect(value: object, where: str) -> Rect:
    if (
        not isinstance(value, list)
        or len(value) != 4
        or not all(isinstance(v, int | float) and not isinstance(v, bool) for v in value)
    ):
        msg = f'{where}: a box is four numbers'
        raise PrintTemplateError(msg)
    x0, y0, x1, y1 = (float(v) for v in value)
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        msg = f'{where}: a box is [x0, y0, x1, y1] with 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1'
        raise PrintTemplateError(msg)
    return (x0, y0, x1, y1)


def _template_slot(obj: object, where: str) -> TemplateSlot:
    body = _check_keys(obj, frozenset({'box'}), _SLOT_KEYS, where)
    sides = body.get('to_trim', [])
    if not isinstance(sides, list) or any(s not in TRIM_SIDES for s in sides):
        msg = f'{where}: to_trim is a list of {", ".join(TRIM_SIDES)}'
        raise PrintTemplateError(msg)
    return TemplateSlot(_rect(body['box'], where), frozenset(sides))


def _template_text(obj: object, where: str, n_slots: int) -> TemplateText:
    body = _check_keys(obj, _TEXT_REQUIRED, _TEXT_KEYS, where)
    for key, allowed in (('role', TEXT_ROLES), ('font', FONTS), ('align', ALIGNS)):
        if body[key] not in allowed:
            msg = f'{where}: {key} must be one of {", ".join(allowed)}, not {body[key]!r}'
            raise PrintTemplateError(msg)
    chars = body['max_chars']
    sizes = (body['size_pt'], body['min_size_pt'])
    if (
        not isinstance(chars, int)
        or chars < 1
        or not all(isinstance(s, int | float) and s > 0 for s in sizes)
    ):
        msg = f'{where}: max_chars is a whole number from 1 and the sizes are positive'
        raise PrintTemplateError(msg)
    if sizes[1] > sizes[0]:
        msg = f'{where}: min_size_pt is above size_pt'
        raise PrintTemplateError(msg)
    slot = body.get('for_slot')
    if slot is not None and not (isinstance(slot, int) and 0 <= slot < n_slots):
        msg = f'{where}: for_slot names no slot of the template'
        raise PrintTemplateError(msg)
    alt = body.get('alt_box')
    return TemplateText(
        role=body['role'],
        box=_rect(body['box'], where),
        max_chars=chars,
        size_pt=float(sizes[0]),
        min_size_pt=float(sizes[1]),
        font=body['font'],
        align=body['align'],
        colour=body.get('colour', DEFAULT_TEXT_COLOUR),
        alt_box=None if alt is None else _rect(alt, where),
        for_slot=slot,
    )


def _template(obj: object) -> Template:
    body = _check_keys(obj, _TEMPLATE_KEYS, _TEMPLATE_KEYS, 'a template')
    tid = body['template_id']
    where = f'template {tid!r}'
    if body['kind'] not in PRINT_KINDS or body['role'] not in PAGE_ROLES:
        msg = f'{where}: kind and role must be known'
        raise PrintTemplateError(msg)
    slots = tuple(_template_slot(s, where) for s in body['slots'])
    texts = tuple(_template_text(t, where, len(slots)) for t in body['texts'])
    return Template(tid, body['kind'], body['role'], str(body['title']), slots, texts)


def parse_templates(raw: object) -> tuple[Template, ...]:
    """The templates of a parsed templates file; an unknown or missing key is an error that names it."""
    body = _check_keys(
        raw, frozenset({'templates'}), frozenset({'comment', 'templates'}), 'the file'
    )
    templates = tuple(_template(t) for t in body['templates'])
    ids = [t.template_id for t in templates]
    for one in ids:
        if ids.count(one) > 1:
            msg = f'template {one!r} is listed twice'
            raise PrintTemplateError(msg)
    return templates


@cache
def load_templates() -> tuple[Template, ...]:
    """Every template of ``examples/print/templates.json``."""
    return parse_templates(json.loads(_FILE.read_text(encoding='utf-8')))


# --- placing a photo in a slot --------------------------------------------------------------


def _area(rect: Sequence[float]) -> float:
    return (rect[2] - rect[0]) * (rect[3] - rect[1])


def _clamp(value: float) -> float:
    return min(max(round(value, 9), 0.0), 1.0)


def slot_box(frame: PageFrame, slot: TemplateSlot) -> Box:
    """A template slot in millimetres: its sides in ``to_trim`` moved to the trim edge, then every side
    that touches the trim grown into the bleed."""
    x0, y0, x1, y1 = frame.live_box(slot.box)
    if 'left' in slot.to_trim:
        x0 = 0.0
    if 'top' in slot.to_trim:
        y0 = 0.0
    if 'right' in slot.to_trim:
        x1 = frame.trim_w_mm
    if 'bottom' in slot.to_trim:
        y1 = frame.trim_h_mm
    return round_box(frame.grow_into_bleed((x0, y0, x1, y1)))


def keep_of(frame: PageFrame, box: Box) -> Rect:
    """The part of a slot that lies inside the safe area, as fractions of the slot: faces stay in it, so a
    slot that runs into the bleed (or past the margins) never puts a face in the part that is cut away."""
    sx0, sy0, sx1, sy1 = frame.safe_box
    w, h = box[2] - box[0], box[3] - box[1]
    return (
        _clamp((sx0 - box[0]) / w),
        _clamp((sy0 - box[1]) / h),
        _clamp((sx1 - box[0]) / w),
        _clamp((sy1 - box[1]) / h),
    )


@dataclass(frozen=True)
class Placed:
    """A photo in a slot: the box it fills, the crop of the photo, how it fits and what it wastes."""

    box: Box
    crop: Rect
    fit: Fit
    waste: float


def fitted(photo_aspect: float, box: Box) -> tuple[float, float]:
    """The width and height of the largest rectangle of ``photo_aspect`` (width over height) inside ``box``."""
    w, h = box[2] - box[0], box[3] - box[1]
    return (w, w / photo_aspect) if photo_aspect >= w / h else (h * photo_aspect, h)


def _whole(photo: BookPhoto, frame: PageFrame, box: Box, *, by_fit: bool) -> Placed:
    """The whole photo inside the safe part of ``box``; it wastes the empty share of that part plus
    ``WHOLE_PENALTY`` (``by_fit``: scaled by how far that share goes toward ``WHOLE_EMPTY_FULL``)."""
    sx0, sy0, sx1, sy1 = frame.safe_box
    inner = round_box((max(box[0], sx0), max(box[1], sy0), min(box[2], sx1), min(box[3], sy1)))
    fw, fh = fitted(photo.subject.aspect, inner)
    empty = 1.0 - fw * fh / ((inner[2] - inner[0]) * (inner[3] - inner[1]))
    penalty = WHOLE_PENALTY * min(1.0, empty / WHOLE_EMPTY_FULL) if by_fit else WHOLE_PENALTY
    return Placed(inner, FULL_FRAME, 'whole', empty + penalty)


def is_letterboxed(photo_aspect: float, placed: Placed) -> bool:
    """Whether a photo shown whole leaves white bands in its slot: the slot's aspect is not within
    ``ASPECT_TOLERANCE`` (the framing rule's own tolerance for "the aspect of the preset") of the photo's."""
    if placed.fit != 'whole':
        return False
    slot_aspect = (placed.box[2] - placed.box[0]) / (placed.box[3] - placed.box[1])
    return abs(photo_aspect - slot_aspect) > ASPECT_TOLERANCE * slot_aspect


def place_photo(
    photo: BookPhoto, frame: PageFrame, slot: TemplateSlot, crop_limit: float | None = None
) -> Placed:
    """The crop of ``photo`` for ``slot`` (``frame_to_aspect`` on the slot's aspect, faces kept in the
    safe part), or the whole photo inside the safe part of the slot when no crop of that shape holds
    every grown face or when the crop leaves out more than ``ANIMAL_LOST_MAX`` of an animal box
    (``FRAME_CUT_LOST_MAX`` of one the photo's own frame cuts). The waste is the share of the photo the crop
    throws away plus ``ANIMAL_CUT_COST`` for each animal box the crop clips; a whole photo wastes the empty
    share of its box plus ``WHOLE_PENALTY`` (by fit, see ``WHOLE_EMPTY_FULL``, when only an animal ruled the
    crop out)."""
    box = slot_box(frame, slot)
    aspect = (box[2] - box[0]) / (box[3] - box[1])
    crop = frame_to_aspect(
        photo.subject, aspect, keep=keep_of(frame, box), drop_cuts=True, crop_limit=crop_limit
    )
    if crop is not None:
        clipped = animals_clipped(photo.subject, crop, ANIMAL_LOST_MAX, FRAME_CUT_LOST_MAX)
        if clipped is not None:
            return Placed(box, crop, 'fill', 1.0 - _area(crop) + ANIMAL_CUT_COST * clipped)
    return _whole(photo, frame, box, by_fit=crop is not None)


def resolution_of(photo: BookPhoto, placed: Placed) -> tuple[float, Level, int]:
    """The ppi the slot prints at, its level and the long side to ask the engine for. The crop's own
    pixels set the ppi: the engine never enlarges, so a small crop stays small."""
    s = photo.subject
    if placed.fit == 'fill':
        crop = placed.crop
        crop_long = max((crop[2] - crop[0]) * s.width, (crop[3] - crop[1]) * s.height)
        shown_mm = max(placed.box[2] - placed.box[0], placed.box[3] - placed.box[1])
    else:
        crop_long = float(max(s.width, s.height))
        shown_mm = max(fitted(s.aspect, placed.box))
    needed = math.ceil(inches(shown_mm) * PPI_OK - _EDGE)
    asked = ladder_side(needed, round(crop_long))
    ppi = ppi_of(min(crop_long, asked), inches(shown_mm))
    return round(ppi, 1), level_of(ppi), asked


def quality_cost(photo: BookPhoto, placed: Placed, frame: PageFrame) -> float:
    """What a photo's softness, small size and a subject its own frame cuts cost in its slot, scaled by the
    share of the page the slot covers: such a photo is cheap in a small slot and dear in a big one."""
    share = (placed.box[2] - placed.box[0]) * (placed.box[3] - placed.box[1])
    share /= frame.trim_w_mm * frame.trim_h_mm
    soft = max(0.0, NEUTRAL_SHARPNESS - photo.sharpness) / NEUTRAL_SHARPNESS
    ppi = resolution_of(photo, placed)[0]
    short = max(0.0, 1.0 - ppi / PPI_OK)
    cut = FRAME_CUT_COST if frame_cut(photo.subject, placed.crop) else 0.0
    return share * (SOFT_COST * soft + RESOLUTION_COST * short + cut)


# --- the page programme ---------------------------------------------------------------------

_Entry = tuple[float, 'str | None', 'tuple[int, int, int] | None']


def _offer(states: dict[int, list[_Entry]], k: int, entry: _Entry) -> None:
    """Keep, per state, the two cheapest entries whose last templates differ."""
    entries = states.setdefault(k, [])
    for idx, old in enumerate(entries):
        if old[1] == entry[1]:
            if entry[0] < old[0]:
                entries[idx] = entry
            break
    else:
        entries.append(entry)
    entries.sort(key=lambda e: (e[0], e[1] or ''))
    del entries[2:]


class BookPlanner:
    """The dynamic programme of a book's body pages: which photos share a page, and under which template."""

    def __init__(
        self,
        photos: Sequence[BookPhoto],
        profile: Profile,
        page_size: PageSize,
        templates: Sequence[Template],
    ) -> None:
        self.photos = photos
        self.frame = page_frame(profile, page_size, 'right' if profile.gutter_mm > 0 else 'single')
        self.by_count: dict[int, list[Template]] = {}
        for t in templates:
            if t.role == 'photos' and 1 <= t.n_photos <= MAX_PER_PAGE:
                self.by_count.setdefault(t.n_photos, []).append(t)
        n = len(photos)
        self.run_left = [0] * (n + 1)
        self.run_start = [True] * (n + 1)
        for i in range(n - 1, -1, -1):
            same = i + 1 < n and photos[i + 1].chapter == photos[i].chapter
            self.run_left[i] = self.run_left[i + 1] + 1 if same else 1
            self.run_start[i + 1] = not same
        top = max(self.by_count, default=1)
        self.min_from = [self._min_pages(i, top) for i in range(n)] + [0]
        self._cost: dict[tuple[int, str], float] = {}
        self._placed: dict[tuple[int, str, int], Placed] = {}

    def _min_pages(self, i: int, top: int) -> int:
        n = len(self.photos)
        total = math.ceil(self.run_left[i] / top)
        j = i + self.run_left[i]
        while j < n:
            total += math.ceil(self.run_left[j] / top)
            j += self.run_left[j]
        return total

    def placed(self, i: int, template: Template, slot_index: int) -> Placed:
        """Photo ``i + slot_index`` in slot ``slot_index`` of ``template`` on a right-hand page."""
        key = (i + slot_index, template.template_id, slot_index)
        if key not in self._placed:
            self._placed[key] = place_photo(
                self.photos[i + slot_index], self.frame, template.slots[slot_index]
            )
        return self._placed[key]

    def page_cost(self, i: int, template: Template) -> float:
        """The cost of a page of ``template`` that starts at photo ``i``: the area its crops throw away, what
        the softness, small size and cut subjects of its photos cost in their slots, the band its slots leave
        empty (``UNUSED_COST``), plus ``PAGE_COST`` (the repeat cost is added by the programme)."""
        key = (i, template.template_id)
        if key not in self._cost:
            slots = range(template.n_photos)
            waste = sum(self.placed(i, template, j).waste for j in slots)
            quality = sum(
                quality_cost(self.photos[i + j], self.placed(i, template, j), self.frame)
                for j in slots
            )
            self._cost[key] = waste + quality + UNUSED_COST * template.unused_share + PAGE_COST
        return self._cost[key]

    def letterboxes(self, i: int, template: Template) -> bool:
        """Whether a page of ``template`` from photo ``i`` shares its page between photos and shows one of
        them whole in a slot of another shape (``is_letterboxed``). A page of one photo is a matte, not a
        gap beside a filled photo, so it never does."""
        return template.n_photos > 1 and any(
            is_letterboxed(self.photos[i + j].subject.aspect, self.placed(i, template, j))
            for j in range(template.n_photos)
        )

    def solve(
        self, target: int | None, *, strict: bool = False
    ) -> tuple[float, list[tuple[int, Template]]] | None:
        """The cheapest page sequence of ``target`` pages (any count when ``None``); ``strict`` leaves out
        the pages that ``letterboxes``. ``None`` when no sequence is left."""
        n = len(self.photos)
        states: list[dict[int, list[_Entry]]] = [{} for _ in range(n + 1)]
        states[0][0] = [(0.0, None, None)]
        for i in range(n):
            for k, entries in states[i].items():
                for count, templates in self.by_count.items():
                    j = i + count
                    k2 = k + 1 if target is not None else 0
                    if count > self.run_left[i] or (
                        target is not None and not self.min_from[j] <= target - k2 <= n - j
                    ):
                        continue
                    for t in templates:
                        if strict and self.letterboxes(i, t):
                            continue
                        base = self.page_cost(i, t)
                        best: _Entry | None = None
                        for idx, e in enumerate(entries):
                            repeat = (
                                REPEAT_COST
                                if e[1] == t.template_id and not self.run_start[i]
                                else 0.0
                            )
                            cost = e[0] + base + repeat
                            if best is None or cost < best[0]:
                                best = (cost, t.template_id, (i, k, idx))
                        if best is not None:
                            _offer(states[j], k2, best)
        final = states[n].get(target if target is not None else 0)
        if not final:
            return None
        return final[0][0], self._trace(states, n, target if target is not None else 0)

    def _trace(
        self, states: list[dict[int, list[_Entry]]], n: int, k_end: int
    ) -> list[tuple[int, Template]]:
        by_id = {t.template_id: t for ts in self.by_count.values() for t in ts}
        pages: list[tuple[int, Template]] = []
        i, k, idx = n, k_end, 0
        while i > 0:
            _cost, label, back = states[i][k][idx]
            assert label is not None
            assert back is not None
            pages.append((back[0], by_id[label]))
            i, k, idx = back
        pages.reverse()
        return pages

    def plan(self, fixed_pages: int, profile: Profile) -> tuple[float, list[tuple[int, Template]]]:
        """The cheapest page sequence whose count plus ``fixed_pages`` (cover, title, chapter and back
        pages) is inside the profile's range and step: the free optimum when it is, else the cheapest
        sequence with the nearest valid count. No page may show a photo whole in a slot of another shape
        beside other photos (``letterboxes``): such a photo goes where its shape fits or on a page of its
        own; only when no sequence of the count is left without one is the rule dropped (the fallback).
        Raises ``PrintLayoutError`` when no count is valid."""
        n = len(self.photos)
        low = self.min_from[0]
        valid = [k for k in range(low, n + 1) if profile.page_count_ok(fixed_pages + k)]
        if not valid:
            top = fixed_pages + n
            if top < profile.min_pages or fixed_pages + low <= profile.max_pages:
                raise PrintLayoutError(
                    'print_too_few_photos',
                    too_few_photos(n, top, profile.min_pages, profile.page_step),
                )
            raise PrintLayoutError('print_too_many_photos', too_many_photos(n, profile.max_pages))
        for strict in (True, False):
            found = self._valid_sequence(valid, strict=strict)
            if found is not None:
                return found
        msg = 'the program found no page sequence'
        raise PrintLayoutError('print_too_few_photos', msg)

    def _valid_sequence(
        self, valid: Sequence[int], *, strict: bool
    ) -> tuple[float, list[tuple[int, Template]]] | None:
        """The free optimum when its page count is one of ``valid``, else the cheapest sequence with the
        nearest valid count; ``None`` when ``solve`` finds none."""
        free = self.solve(None, strict=strict)
        if free is None or len(free[1]) in valid:
            return free
        goal = min(valid, key=lambda k: (abs(k - len(free[1])), k))
        return self.solve(goal, strict=strict)


def book_fixed_pages(profile: Profile, n_chapters: int) -> int:
    """The pages of a book that hold no photo of their own: the title page, a page per chapter and the
    cover and back page when the profile asks for them."""
    return 1 + n_chapters + (2 if profile.cover_pages == 'first_last' else 0)


def min_book_photos(profile: Profile) -> int:
    """The fewest photos any book of ``profile`` can be made of: one photo per page (the widest the
    layout goes) and no chapter page still has to reach ``min_pages``. Fewer is a certain refusal."""
    return max(1, profile.min_pages - book_fixed_pages(profile, 0))


# --- assembling the pages -------------------------------------------------------------------


def faces_in_mm(photo: BookPhoto, placed: Placed) -> list[Box]:
    """The grown faces of a placed photo, in page millimetres."""
    x0, y0, x1, y1 = placed.box
    if placed.fit == 'fill':
        c = placed.crop
        ox, oy, sx, sy = x0, y0, (x1 - x0) / (c[2] - c[0]), (y1 - y0) / (c[3] - c[1])
        cx, cy = c[0], c[1]
    else:
        fw, fh = fitted(photo.subject.aspect, placed.box)
        ox, oy = x0 + ((x1 - x0) - fw) / 2, y0 + ((y1 - y0) - fh) / 2
        sx, sy, cx, cy = fw, fh, 0.0, 0.0
    out = []
    for face in photo.subject.faces:
        g = grow_face(face)
        out.append(
            (
                ox + (g[0] - cx) * sx,
                oy + (g[1] - cy) * sy,
                ox + (g[2] - cx) * sx,
                oy + (g[3] - cy) * sy,
            )
        )
    return out


def _overlaps(a: Box, b: Box) -> bool:
    return (
        a[0] < b[2] - _EDGE and b[0] < a[2] - _EDGE and a[1] < b[3] - _EDGE and b[1] < a[3] - _EDGE
    )


def shorten_text(text: str, max_chars: int) -> tuple[str, bool]:
    if len(text) <= max_chars:
        return text, False
    return text[: max_chars - 1].rstrip() + '…', True


class PageBuilder:
    """One page: slots from the photos, texts from the words, with faces kept clear of the texts."""

    def __init__(
        self, page_id: str, template: Template, frame: PageFrame, crop_limit: float | None = None
    ) -> None:
        self.page_id = page_id
        self.crop_limit = crop_limit
        """The most of a photo a slot crop may leave out (a collage's ``MAX_CROP``); ``None``: no limit."""
        self.template = template
        self.frame = frame
        self.slots: list[Slot] = []
        self.texts: list[TextBox] = []
        self.warnings: list[LayoutWarning] = []
        self.faces: list[Box] = []
        self.scale = min(frame.trim_w_mm, frame.trim_h_mm) / SAFE_TEXT_MIN_PT_SCALE_MM

    def add_photo(self, index: int, photo: BookPhoto, locked: bool = False) -> None:
        tslot = self.template.slots[index]
        placed = place_photo(photo, self.frame, tslot, self.crop_limit)
        ppi, level, asked = resolution_of(photo, placed)
        slot_id = f'{self.page_id}-s{index}'
        self.slots.append(
            Slot(
                slot_id,
                placed.box,
                photo.photo_key,
                placed.crop,
                placed.fit,
                locked,
                ppi,
                level,
                asked,
            )
        )
        self.faces.extend(faces_in_mm(photo, placed))
        if placed.fit == 'whole':
            self.warnings.append(LayoutWarning('photo_shown_whole', self.page_id, slot_id))

    def add_text(self, index: int, text: str | None) -> None:
        spec = self.template.texts[index]
        if not text:
            return
        text, cut = shorten_text(text, spec.max_chars)
        text_id = f'{self.page_id}-t{index}'
        if cut:
            self.warnings.append(LayoutWarning('text_shortened', self.page_id, None))
        box = round_box(self.frame.live_box(spec.box))
        if spec.for_slot is not None or spec.alt_box is not None:
            box_or_none = self._clear_of_faces(spec, box)
            if box_or_none is None:
                return
            box = box_or_none
        self.texts.append(
            TextBox(
                text_id=text_id,
                role=spec.role,
                text=text,
                box_mm=box,
                size_pt=round(spec.size_pt * self.scale, 1),
                min_size_pt=round(spec.min_size_pt * self.scale, 1),
                font=spec.font,
                align=spec.align,
                colour=spec.colour,
                editable=True,
                max_chars=spec.max_chars,
            )
        )

    def _clear_of_faces(self, spec: TemplateText, box: Box) -> Box | None:
        if not any(_overlaps(box, f) for f in self.faces):
            return box
        if spec.alt_box is not None:
            alt = round_box(self.frame.live_box(spec.alt_box))
            if not any(_overlaps(alt, f) for f in self.faces):
                self.warnings.append(LayoutWarning('caption_moved', self.page_id, None))
                return alt
        self.warnings.append(LayoutWarning('caption_dropped', self.page_id, None))
        return None

    def page(self) -> Page:
        return Page(
            page_id=self.page_id,
            role=self.template.role,
            template_id=self.template.template_id,
            frame=self.frame,
            slots=tuple(self.slots),
            texts=tuple(self.texts),
        )


@dataclass(frozen=True)
class _Spec:
    template: Template
    photos: tuple[BookPhoto, ...] = ()
    words: Mapping[str, str | None] | None = None


def _by_role(templates: Sequence[Template], role: str) -> Template:
    for t in templates:
        if t.role == role and t.kind == 'book':
            return t
    msg = f'no book template of the role {role!r}'
    raise PrintTemplateError(msg)


def without_repeats(words: dict[str, str | None], heading: str) -> dict[str, str | None]:
    """``words`` with every line that says what the ``heading`` line already says left out (ignoring case
    and spaces): a title page of a day does not print the day three times."""
    seen = {_plain(words.get(heading))}
    out = {heading: words.get(heading)}
    for role, text in words.items():
        if role != heading:
            out[role] = None if _plain(text) in seen else text
            seen.add(_plain(text))
    return out


def _plain(text: str | None) -> str:
    return ' '.join((text or '').casefold().split())


def _divider_at(photos: Sequence[BookPhoto], start: int, options: BookOptions) -> Chapter | None:
    """The chapter whose divider page opens before ``photos[start]``, or ``None``: no chapter starts there,
    or the chapter is named like the book and its divider would repeat the title page."""
    chapter = photos[start].chapter
    if chapter is None or (start > 0 and photos[start - 1].chapter == chapter):
        return None
    return None if _plain(chapter.title) == _plain(options.title) else chapter


MAX_SUMMARY_PLACES: Final = 3


def _chapter_summary(photos: Sequence[BookPhoto], start: int, chapter: Chapter) -> str:
    """The words of a chapter page whose chapter has none: its photo count and the towns of its photos, the
    towns with most photos first (a tie goes to the town met first). A date alone made a sparse divider."""
    members = []
    for photo in photos[start:]:
        if photo.chapter != chapter:
            break
        members.append(photo)
    seen: dict[str, int] = {}
    for photo in members:
        if photo.place:
            seen[photo.place] = seen.get(photo.place, 0) + 1
    places = sorted(seen, key=lambda name: -seen[name])[:MAX_SUMMARY_PLACES]
    return chapter_summary(len(members), places)


def _specs(
    photos: Sequence[BookPhoto],
    plan: list[tuple[int, Template]],
    profile: Profile,
    options: BookOptions,
    templates: Sequence[Template],
) -> list[_Spec]:
    specs: list[_Spec] = []
    covers = profile.cover_pages == 'first_last'
    if covers:
        cover = options.cover_photo or photos[0]
        specs.append(_Spec(_by_role(templates, 'cover'), (cover,), {'title': options.title}))
    words = without_repeats(
        {'title': options.title, 'subtitle': options.subtitle, 'date': options.period}, 'title'
    )
    specs.append(_Spec(_by_role(templates, 'title'), (), words))
    for start, template in plan:
        chapter = _divider_at(photos, start, options)
        if chapter is not None:
            words = without_repeats(
                {
                    'chapter': chapter.title,
                    'caption': chapter.caption or _chapter_summary(photos, start, chapter),
                },
                'chapter',
            )
            specs.append(_Spec(_by_role(templates, 'chapter'), (), words))
        specs.append(_Spec(template, tuple(photos[start : start + template.n_photos])))
    if covers:
        specs.append(_Spec(_by_role(templates, 'back')))
    return specs


def layout_book(
    photos: Sequence[BookPhoto],
    profile: Profile,
    page_size: PageSize,
    options: BookOptions,
    *,
    templates: Sequence[Template] | None = None,
) -> BookLayout:
    """The pages of a book of ``photos`` (in their order) under ``profile`` on ``page_size``.

    A cover and a back page when the profile asks for them, a title page, a chapter page before each
    chapter, and the body pages the programme chose; every slot framed by ``frame_to_aspect`` with its
    faces inside the safe area, every text inside the safe area and clear of every grown face. Raises
    ``PrintLayoutError`` (``print_too_few_photos``, ``print_too_many_photos``) when no page count the
    profile accepts can hold the photos.
    """
    chosen = list(templates if templates is not None else load_templates())
    book = [t for t in chosen if t.kind == 'book']
    if 'book' not in profile.kinds:
        msg = f'the profile {profile.profile_id!r} does not print books'
        raise ValueError(msg)
    if not photos:
        raise PrintLayoutError(
            'print_too_few_photos', too_few_photos(0, 0, profile.min_pages, profile.page_step)
        )
    planner = BookPlanner(photos, profile, page_size, book)
    n_runs = sum(
        1 for i in range(len(photos)) if planner.run_start[i] and _divider_at(photos, i, options)
    )
    fixed = book_fixed_pages(profile, n_runs)
    cost, plan = planner.plan(fixed, profile)
    specs = _specs(photos, plan, profile, options, book)
    pages: list[Page] = []
    warnings: list[LayoutWarning] = []
    for number, spec in enumerate(specs, start=1):
        side = book_page_side(profile, number, len(specs))
        builder = PageBuilder(
            f'page-{number:04d}', spec.template, page_frame(profile, page_size, side)
        )
        for index, photo in enumerate(spec.photos):
            builder.add_photo(index, photo)
        for index, text in enumerate(spec.template.texts):
            if spec.words is not None:
                value = spec.words.get(text.role)
            elif text.for_slot is not None and options.captions:
                value = spec.photos[text.for_slot].caption
            else:
                value = None
            builder.add_text(index, value)
        pages.append(builder.page())
        warnings.extend(builder.warnings)
    return BookLayout(tuple(pages), tuple(warnings), cost)
