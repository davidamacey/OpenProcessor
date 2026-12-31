"""Wire models of chapter 12: printed books, calendars, prints, collages and contact sheets.

Spec: chapter 12's ``INTERFACE.md`` sections 5, 6, 10, 11 and 12 (the stored document, the layout
rules, the served words, the routes and these models). Ids are wire ids, never integer keys; every
geometry is in millimetres from the top-left corner of the trim box (a slot's ``crop`` is a
normalized rectangle of the oriented photo); every color is opaque ``#rrggbb`` (no alpha: the shops
want no transparency). A job route answers ``JobRefWire`` (``config_common``); the base classes and
example helpers come from ``library_organise`` (one copy).

``PrintCreate.options`` is a discriminated union
(https://pydantic.dev/docs/validation/latest/concepts/unions/): each options model carries its
``kind`` as a ``Literal``, and a create whose options belong to another kind is refused.

Pydantic v2 models, one example each (``json_schema_extra``), exported to
``contracts/openapi/library_models.json``.
"""

from __future__ import annotations

import datetime as dt
from typing import Annotated, Any, Literal, Self

from pydantic import AfterValidator, Field, model_validator

from src.domain.print_words import RESOLUTION_WORDS
from src.schemas.curation.library_organise import (
    ALBUM_ID,
    IMAGE_ID,
    LibraryResponse,
    LibrarySelection,
    LibraryWire,
    PhotoTile,
    collect_wire_models,
    example,
    sample,
)
from src.schemas.curation.privacy_display import PictureRedaction
from src.schemas.curation.wire_base import StoredText, examples


PrintKind = Literal['book', 'calendar', 'prints', 'collage', 'contact_sheet']
PrintState = Literal['laying_out', 'draft', 'failed']
PageRole = Literal['cover', 'title', 'chapter', 'photos', 'month', 'sheet', 'back']
PageSide = Literal['left', 'right', 'single']
SlotFit = Literal['fill', 'whole']
TrimSide = Literal['left', 'top', 'right', 'bottom']
PpiLevel = Literal['ok', 'soft', 'low']
TextRole = Literal[
    'title',
    'subtitle',
    'chapter',
    'caption',
    'date',
    'place',
    'month',
    'weekday',
    'day',
    'holiday',
    'birthday',
    'file_name',
    'page_number',
]
TextFont = Literal['sans', 'sans_bold', 'serif']
TextAlign = Literal['left', 'centre', 'right']
PrintStandard = Literal['pdf_x4', 'pdf_plain']
CoverPages = Literal['none', 'first_last']
FirstPageSide = Literal['right', 'any']
WeekStart = Literal['monday', 'sunday', 'saturday']
OutputMedia = Literal['pdf', 'zip']
PrintOutputStatus = Literal['queued', 'running', 'done', 'failed', 'stale']

MAX_PRINT_SIZES = 12

MAX_EDIT_PAGES = 1_000
MAX_LIST_PAGE = 50
MAX_PAGE_SLOTS = 200
MAX_PAGE_TEXTS = 300
MAX_PAGE_SHAPES = 300
MAX_TEXT_CHARS = 2_000
MAX_WARNINGS = 1_000
"""The most warnings a document or an output serves; ``warnings_total`` says how many there were."""

PRINT_ID = '01934f2e-7b1c-7a3d-8e52-4c0d9a6b1f10'
OUTPUT_ID = '01934f30-2a44-7c10-9b6e-5d1e8f3a7c21'
JOB_ID = 'f8b0d2e4-6a7c-4b13-9e5f-7a9c1d3e5fba'
MEMORY_ID = '2c7e9a40-8f1b-4d63-a0b5-3e6d1c9f8a72'
_LIB = '/curation/projects/holiday/library'


def _ordered_box(box: list[float]) -> list[float]:
    x0, y0, x1, y1 = box
    if not (x0 < x1 and y0 < y1):
        raise ValueError('a box is [x0, y0, x1, y1] with x0 < x1 and y0 < y1')
    return box


def _unit_box(box: list[float]) -> list[float]:
    x0, y0, x1, y1 = _ordered_box(box)
    if not (x0 >= 0.0 and x1 <= 1.0 and y0 >= 0.0 and y1 <= 1.0):
        raise ValueError('a rectangle is [x0, y0, x1, y1] with every value from 0 to 1')
    return box


_FOUR = Field(min_length=4, max_length=4)
BoxMm = Annotated[list[float], _FOUR, AfterValidator(_ordered_box)]
UnitBox = Annotated[list[float], _FOUR, AfterValidator(_unit_box)]
SizeMm = Annotated[list[float], Field(min_length=2, max_length=2)]
Colour = Annotated[
    str, Field(pattern=r'^#[0-9a-f]{6}$', description='Opaque `#rrggbb`, lower case.')
]
IsoDay = Annotated[
    str,
    Field(pattern=r'^\d{4}-\d{2}-\d{2}$', description='A date, no time.'),
    AfterValidator(lambda day: dt.date.fromisoformat(day).isoformat()),
]
Millimetres = Annotated[float, Field(ge=0.0, le=2_000.0)]


# --- the source, the profiles, the sizes, the templates ---------------------------------


class PrintRange(LibraryWire):
    """A stretch of dates: both days are included."""

    model_config = example(start='2019-06-10', end='2019-06-24')

    start: IsoDay
    end: IsoDay

    @model_validator(mode='after')
    def _in_order(self) -> Self:
        if dt.date.fromisoformat(self.end) < dt.date.fromisoformat(self.start):
            raise ValueError('`end` is before `start`')
        return self


class PrintSource(LibraryWire):
    """Where the photos come from: exactly one of a memory, an album, a range of dates or a selection."""

    model_config = example(memory_id=MEMORY_ID)

    memory_id: str | None = None
    album_id: str | None = None
    range: PrintRange | None = None
    selection: LibrarySelection | None = None

    @model_validator(mode='after')
    def _exactly_one(self) -> Self:
        given = [
            name
            for name in ('memory_id', 'album_id', 'range', 'selection')
            if getattr(self, name) is not None
        ]
        if len(given) != 1:
            raise ValueError(
                'give exactly one of `memory_id`, `album_id`, `range` or `selection`, '
                f'got {len(given)}'
            )
        return self


class PageSize(LibraryResponse):
    """A finished page size of a book, calendar, collage or sheet."""

    model_config = example(
        page_size_id='prodigi_210x210', title='Square 210 x 210 mm', width_mm=210.0, height_mm=210.0
    )

    page_size_id: str
    title: str
    width_mm: Millimetres
    height_mm: Millimetres


class PrintSize(LibraryResponse):
    """A print size of the `prints` kind."""

    model_config = example(
        print_size_id='4x6_in', title='4 x 6 in', width_mm=101.6, height_mm=152.4
    )

    print_size_id: str
    title: str
    width_mm: Millimetres
    height_mm: Millimetres


class PrintProfile(LibraryResponse):
    """What a print shop (or an office printer) asks of the file; the figures are read from the shop's page."""

    model_config = example(
        profile_id='prodigi_book',
        title='Prodigi photo book',
        description='One PDF of single pages, no bleed, 10 mm safety margin, PDF/X-4.',
        kinds=['book'],
        standard='pdf_x4',
        bleed_mm=0.0,
        safe_mm=10.0,
        gutter_mm=0.0,
        page_size_ids=['prodigi_210x210', 'prodigi_280x280'],
        min_pages=20,
        max_pages=100,
        page_step=2,
        cover_pages='first_last',
        first_page_side='any',
        summary='PDF/X-4 for print shops, no bleed',
        source_url='https://www.prodigi.com/blog/photo-books-technical-guide/',
        checked_on='2026-11-30',
    )

    profile_id: str
    title: str
    description: str
    kinds: list[PrintKind]
    standard: PrintStandard
    bleed_mm: Millimetres
    safe_mm: Millimetres
    gutter_mm: Millimetres
    page_size_ids: list[str]
    min_pages: int = Field(ge=1)
    max_pages: int = Field(ge=1)
    page_step: int = Field(ge=1)
    cover_pages: CoverPages
    first_page_side: FirstPageSide
    summary: str = Field(
        description='One sentence naming the standard and the bleed, e.g. "PDF/X-4 for print shops, '
        '3 mm bleed".'
    )
    source_url: str | None = Field(
        description='The shop page the figures were read from; null for an office printer.'
    )
    checked_on: IsoDay | None = Field(
        description='The day that page was read; null for an office printer.'
    )


class PrintKindInfo(LibraryResponse):
    """A kind with its served label and sentence."""

    model_config = example(
        kind='calendar', label='Printed calendar', description='Twelve months, each with a photo.'
    )

    kind: PrintKind
    label: str
    description: str


class PrintProfiles(LibraryResponse):
    """``GET {L}/prints/profiles``."""

    model_config = example(
        kinds=[sample(PrintKindInfo)],
        profiles=[sample(PrintProfile)],
        page_sizes=[sample(PageSize)],
        print_sizes=[sample(PrintSize)],
        default_profile_id='prodigi_book',
        default_page_size_id='prodigi_210x210',
    )

    kinds: list[PrintKindInfo]
    profiles: list[PrintProfile]
    page_sizes: list[PageSize]
    print_sizes: list[PrintSize]
    default_profile_id: str = Field(description="This library's default, from its holiday country.")
    default_page_size_id: str


class TemplateSlot(LibraryResponse):
    """A photo box of a template, as fractions of the live area (the trim inside the margins)."""

    model_config = example(box=[0.0, 0.0, 1.0, 0.8], to_trim=['left', 'top', 'right'])

    box: UnitBox
    to_trim: list[TrimSide] = Field(
        description='The sides that run out to the trim edge (and into the bleed), not to the margin.'
    )


class TemplateText(LibraryResponse):
    """A text box of a template, as fractions of the live area."""

    model_config = example(
        role='caption', box=[0.0, 0.84, 1.0, 1.0], max_chars=80, alt_box=None, for_slot=0
    )

    role: TextRole
    box: UnitBox
    max_chars: int = Field(ge=1)
    alt_box: UnitBox | None = Field(
        description='Where the text goes when its first place would cover a face; null: nowhere else.'
    )
    for_slot: int | None = Field(
        description='The index of the photo slot this text belongs to (a caption); null for a page text.'
    )


class PrintTemplate(LibraryResponse):
    """One page template: its slots and text boxes."""

    model_config = example(
        template_id='book_1_caption',
        kind='book',
        role='photos',
        title='One photo with a caption',
        n_photos=1,
        slots=[sample(TemplateSlot)],
        texts=[sample(TemplateText)],
    )

    template_id: str
    kind: PrintKind
    role: PageRole
    title: str
    n_photos: int = Field(ge=0)
    slots: list[TemplateSlot]
    texts: list[TemplateText]


class PrintTemplates(LibraryResponse):
    """``GET {L}/prints/templates?kind=``."""

    model_config = example(templates=[sample(PrintTemplate)])

    templates: list[PrintTemplate]


# --- the options of each kind, and the create request -------------------------------------


class BookOptions(LibraryWire):
    model_config = example(kind='book', captions=True)

    kind: Literal['book']
    captions: bool = Field(
        default=True, description='Place and day under a photo where the template has room.'
    )


class CalendarOptions(LibraryWire):
    model_config = example(
        kind='calendar', year=2027, start_month=1, week_starts=None, holidays=True, birthdays=True
    )

    kind: Literal['calendar']
    year: int = Field(ge=1900, le=2200)
    start_month: int = Field(default=1, ge=1, le=12)
    week_starts: WeekStart | None = Field(
        default=None, description="Null: the library's own default, from its holiday country."
    )
    holidays: bool = True
    birthdays: bool = True


class PrintsOptions(LibraryWire):
    model_config = example(kind='prints', size_ids=['4x6_in', '10x15_cm'], border_mm=0.0)

    kind: Literal['prints']
    size_ids: list[str] = Field(min_length=1, max_length=MAX_PRINT_SIZES)
    border_mm: Millimetres = 0.0


class CollageOptions(LibraryWire):
    model_config = example(kind='collage')

    kind: Literal['collage']


class ContactSheetOptions(LibraryWire):
    model_config = example(kind='contact_sheet', columns=5, file_names=True, dates=True)

    kind: Literal['contact_sheet']
    columns: int = Field(default=5, ge=3, le=8)
    file_names: bool = True
    dates: bool = True


PrintOptions = Annotated[
    BookOptions | CalendarOptions | PrintsOptions | CollageOptions | ContactSheetOptions,
    Field(discriminator='kind'),
]


class PrintCreate(LibraryWire):
    """``POST {L}/prints``: answers 202 ``PrintStarted``."""

    model_config = examples(
        {
            'kind': 'book',
            'source': {'memory_id': MEMORY_ID},
            'profile_id': 'prodigi_book',
            'page_size_id': 'prodigi_210x210',
            'title': 'Summer in Lisbon',
            'options': {'kind': 'book', 'captions': True},
        },
        {
            'kind': 'calendar',
            'source': {'album_id': ALBUM_ID},
            'profile_id': 'office',
            'page_size_id': 'a4_landscape',
            'title': None,
            'options': {
                'kind': 'calendar',
                'year': 2027,
                'start_month': 1,
                'week_starts': None,
                'holidays': True,
                'birthdays': True,
            },
        },
    )

    kind: PrintKind
    source: PrintSource
    profile_id: str
    page_size_id: str
    title: StoredText | None = Field(
        default=None, max_length=200, description="Null: the source's own title."
    )
    options: PrintOptions

    @model_validator(mode='after')
    def _options_of_the_kind(self) -> Self:
        if self.options.kind != self.kind:
            raise ValueError(f'options of kind `{self.options.kind}` for a `{self.kind}`')
        return self


class PrintStarted(LibraryResponse):
    model_config = example(print_id=PRINT_ID, job_id=JOB_ID)

    print_id: str
    job_id: str


# --- the document: pages, slots, texts, shapes -----------------------------------------


class PrintSlot(PictureRedaction):
    """A photo box of a page, in millimetres from the top-left of the trim box.

    A slot whose photo may no longer be printed (erased, or not eligible now) is `stale`: its photo
    and thumbnail are null and the texts that came from it are served empty.
    """

    model_config = example(
        slot_id='s1',
        box_mm=[10.0, 10.0, 200.0, 150.0],
        image_id=IMAGE_ID,
        thumb_url=f'/curation/projects/holiday/images/{IMAGE_ID}/thumbnail',
        crop=[0.0, 0.1, 1.0, 0.9],
        fit='fill',
        ppi=212.0,
        ppi_level='soft',
        ppi_words=RESOLUTION_WORDS['soft'],
        locked=False,
        stale=False,
        redact=[],
        redact_pending=False,
    )

    slot_id: str
    box_mm: BoxMm
    image_id: str | None = Field(description='Null when the photo was erased.')
    thumb_url: str | None = Field(description='Null when `stale`.')
    crop: UnitBox = Field(description='A rectangle of the oriented photo, as fractions.')
    fit: SlotFit
    ppi: float | None = Field(
        ge=0.0, description='Pixels per inch of the crop in this box; null when `stale`.'
    )
    ppi_level: PpiLevel | None = Field(
        description='`ok` from 300, `soft` from 150, `low` below; null when `stale`.'
    )
    ppi_words: str | None = Field(description='The sentence for `ppi_level`; null when `stale`.')
    locked: bool = Field(description='The person chose the photo or the crop.')
    stale: bool


class PrintText(LibraryResponse):
    """A text box of a page."""

    model_config = example(
        text_id='t1',
        role='caption',
        text='Alfama, June 14, 2019',
        box_mm=[20.0, 160.0, 196.0, 175.0],
        size_pt=11.0,
        min_size_pt=8.0,
        font='sans',
        align='centre',
        colour='#1f2328',
        editable=True,
        max_chars=80,
    )

    text_id: str
    role: TextRole
    text: str = Field(max_length=MAX_TEXT_CHARS)
    box_mm: BoxMm
    size_pt: float = Field(gt=0.0, le=500.0)
    min_size_pt: float = Field(gt=0.0, le=500.0)
    font: TextFont
    align: TextAlign
    colour: Colour
    editable: bool
    max_chars: int = Field(ge=1, le=MAX_TEXT_CHARS)


class PrintShape(LibraryResponse):
    """A filled or stroked rectangle (a page color, a calendar grid line)."""

    model_config = example(
        box_mm=[0.0, 0.0, 210.0, 210.0], fill='#ffffff', stroke=None, stroke_pt=0.0
    )

    box_mm: BoxMm
    fill: Colour | None
    stroke: Colour | None
    stroke_pt: float = Field(ge=0.0, le=100.0)


class PrintPage(LibraryResponse):
    """One page with its served geometry."""

    model_config = example(
        page_id='p1',
        role='photos',
        template_id='book_1_caption',
        slots=[sample(PrintSlot)],
        texts=[sample(PrintText)],
        shapes=[sample(PrintShape)],
        trim_mm=[210.0, 210.0],
        bleed_mm=0.0,
        safe_mm=10.0,
        gutter_mm=0.0,
        side='right',
    )

    page_id: str = Field(description='Stable through edits.')
    role: PageRole
    template_id: str
    slots: list[PrintSlot] = Field(max_length=MAX_PAGE_SLOTS)
    texts: list[PrintText] = Field(max_length=MAX_PAGE_TEXTS)
    shapes: list[PrintShape] = Field(max_length=MAX_PAGE_SHAPES)
    trim_mm: SizeMm = Field(description='[width, height] of the finished page.')
    bleed_mm: Millimetres
    safe_mm: Millimetres
    gutter_mm: Millimetres
    side: PageSide


class PrintWarning(LibraryResponse):
    """Something the person should know, with its words."""

    model_config = example(
        code='print_slot_stale',
        sentence='A photo of this page can no longer be printed.',
        page_id='p3',
        slot_id='s1',
    )

    code: str
    sentence: str
    page_id: str | None
    slot_id: str | None


class PrintOutput(LibraryResponse):
    """``GET {L}/prints/{print_id}/output``: the newest export of a document."""

    model_config = example(
        output_id=OUTPUT_ID,
        status='done',
        progress=1.0,
        layout_revision=7,
        media='pdf',
        size_bytes=48_000_000,
        page_count=24,
        warnings=[sample(PrintWarning)],
        warnings_total=1,
        warnings_note=None,
        file_url=f'{_LIB}/prints/{PRINT_ID}/output/file',
        created_at='2026-12-04T10:15:00Z',
    )

    output_id: str
    status: PrintOutputStatus = Field(
        description='`stale` (read now, not stored) when a photo of the document can no longer be '
        'printed or the file was removed: no `file_url`, export again.'
    )
    progress: float = Field(ge=0.0, le=1.0)
    layout_revision: int = Field(
        ge=0,
        description="The document's `revision` this output was made from; older than the document's "
        'now means the output is out of date.',
    )
    media: OutputMedia
    size_bytes: int | None = Field(ge=0)
    page_count: int | None = Field(ge=0)
    warnings: list[PrintWarning] = Field(max_length=MAX_WARNINGS)
    warnings_total: int = Field(
        ge=0,
        description='How many warnings the export had; `warnings` holds the first ones when it had more '
        f'than {MAX_WARNINGS}.',
    )
    warnings_note: str | None = Field(
        description='The served sentence to show under the list when `warnings` holds only the first ones; '
        'null when it holds them all.'
    )
    file_url: str | None = Field(description='Null until `done`, and once the file is swept.')
    created_at: str


def _slot_row(
    slot_id: str, box: list[float], ppi: float, level: str, words: str, crop: list[float]
) -> dict[str, Any]:
    return {
        'slot_id': slot_id,
        'box_mm': box,
        'image_id': IMAGE_ID,
        'thumb_url': f'/curation/projects/holiday/images/{IMAGE_ID}/thumbnail',
        'crop': crop,
        'fit': 'fill',
        'ppi': ppi,
        'ppi_level': level,
        'ppi_words': words,
        'locked': False,
        'stale': False,
    }


def _text_row(
    text_id: str, role: str, text: str, box: list[float], size: float, align: str, max_chars: int
) -> dict[str, Any]:
    return {
        'text_id': text_id,
        'role': role,
        'text': text,
        'box_mm': box,
        'size_pt': size,
        'min_size_pt': 8.0,
        'font': 'serif' if role in ('title', 'chapter') else 'sans',
        'align': align,
        'colour': '#1f2328',
        'editable': True,
        'max_chars': max_chars,
    }


def _page_row(
    page_id: str,
    role: str,
    template: str,
    side: str,
    slots: list[dict[str, Any]],
    texts: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        'page_id': page_id,
        'role': role,
        'template_id': template,
        'slots': slots,
        'texts': texts,
        'shapes': [],
        'trim_mm': [210.0, 210.0],
        'bleed_mm': 0.0,
        'safe_mm': 10.0,
        'gutter_mm': 0.0,
        'side': side,
    }


_SHARP = RESOLUTION_WORDS['ok']
_SOFT = RESOLUTION_WORDS['soft']
_PAGES = [
    _page_row(
        'p1',
        'cover',
        'book_cover',
        'single',
        [_slot_row('s1', [0.0, 0.0, 210.0, 210.0], 341.0, 'ok', _SHARP, [0.0, 0.0, 1.0, 1.0])],
        [
            _text_row(
                't1', 'title', 'Summer in Lisbon', [20.0, 150.0, 190.0, 175.0], 28.0, 'centre', 40
            )
        ],
    ),
    _page_row(
        'p2',
        'title',
        'book_title',
        'right',
        [],
        [
            _text_row(
                't2', 'title', 'Summer in Lisbon', [20.0, 80.0, 190.0, 110.0], 28.0, 'centre', 40
            ),
            _text_row(
                't3',
                'subtitle',
                'June 10 to June 24, 2019',
                [20.0, 115.0, 190.0, 130.0],
                12.0,
                'centre',
                60,
            ),
        ],
    ),
    _page_row(
        'p3',
        'photos',
        'book_1_caption',
        'left',
        [_slot_row('s1', [10.0, 10.0, 200.0, 165.0], 212.0, 'soft', _SOFT, [0.0, 0.1, 1.0, 0.9])],
        [
            _text_row(
                't4',
                'caption',
                'Alfama, June 14, 2019',
                [10.0, 172.0, 200.0, 190.0],
                11.0,
                'centre',
                80,
            )
        ],
    ),
    _page_row(
        'p4',
        'photos',
        'book_2_stacked',
        'right',
        [
            _slot_row('s1', [10.0, 10.0, 200.0, 98.0], 336.0, 'ok', _SHARP, [0.0, 0.2, 1.0, 0.8]),
            _slot_row('s2', [10.0, 112.0, 200.0, 200.0], 322.0, 'ok', _SHARP, [0.0, 0.1, 1.0, 0.7]),
        ],
        [],
    ),
    _page_row(
        'p5',
        'chapter',
        'book_chapter',
        'left',
        [],
        [
            _text_row('t5', 'chapter', 'Belem', [20.0, 85.0, 190.0, 105.0], 24.0, 'left', 40),
            _text_row(
                't6',
                'caption',
                'A day by the river.',
                [20.0, 110.0, 190.0, 130.0],
                11.0,
                'left',
                120,
            ),
        ],
    ),
]
DOCUMENT_EXAMPLE: dict[str, Any] = {
    'print_id': PRINT_ID,
    'kind': 'book',
    'title': 'Summer in Lisbon',
    'source': {'memory_id': MEMORY_ID},
    'profile_id': 'prodigi_book',
    'page_size_id': 'prodigi_210x210',
    'options': {'kind': 'book', 'captions': True},
    'state': 'draft',
    'revision': 3,
    'pages': _PAGES,
    'warnings': [
        {
            'code': 'print_resolution_soft',
            'sentence': _SOFT,
            'page_id': 'p3',
            'slot_id': 's1',
        }
    ],
    'warnings_total': 1,
    'warnings_note': None,
    'output': None,
}


class PrintDocument(LibraryResponse):
    """``GET {L}/prints/{print_id}`` and the answer of an edit."""

    model_config = example(**DOCUMENT_EXAMPLE)

    print_id: str
    kind: PrintKind
    title: str
    source: PrintSource
    profile_id: str
    page_size_id: str
    options: PrintOptions
    state: PrintState
    revision: int = Field(description='Send as `expected_revision` with an edit.')
    pages: list[PrintPage] = Field(max_length=MAX_EDIT_PAGES)
    warnings: list[PrintWarning] = Field(max_length=MAX_WARNINGS)
    warnings_total: int = Field(
        ge=0,
        description='How many warnings the document has; `warnings` holds the first ones when it has more '
        f'than {MAX_WARNINGS}. Each slot still carries its own resolution level.',
    )
    warnings_note: str | None = Field(
        description='The served sentence to show with the warnings when `warnings` holds only the first ones; '
        'null when it holds them all.'
    )
    output: PrintOutput | None = Field(
        description='The newest output; null before the first export.'
    )


class PrintCard(PictureRedaction):
    """One document in the list."""

    model_config = example(
        print_id=PRINT_ID,
        kind='book',
        title='Summer in Lisbon',
        state='draft',
        page_count=24,
        photo_count=60,
        profile_title='Prodigi photo book',
        page_size_title='210 x 210 mm',
        cover_url=f'/curation/projects/holiday/images/{IMAGE_ID}/thumbnail',
        output_status='done',
        created_at='2026-12-04T09:58:00Z',
        updated_at='2026-12-04T10:15:00Z',
        redact=[],
        redact_pending=False,
    )

    print_id: str
    kind: PrintKind
    title: str
    state: PrintState
    page_count: int = Field(ge=0)
    photo_count: int = Field(ge=0, description='The photos the pages hold.')
    profile_title: str = Field(description="The document's print profile, by its served name.")
    page_size_title: str = Field(description="The document's page size, by its served name.")
    cover_url: str | None
    output_status: PrintOutputStatus | None = Field(
        description='The newest output; null before the first export. `stale` (read now, not stored) as for '
        "the document's own `output`: a photo of the document can no longer be printed, so export again."
    )
    created_at: str
    updated_at: str


class Prints(LibraryResponse):
    """``GET {L}/prints?cursor=&limit=``: newest first, a keyset cursor."""

    model_config = example(prints=[sample(PrintCard)], next_cursor=None)

    prints: list[PrintCard] = Field(max_length=MAX_LIST_PAGE)
    next_cursor: str | None = Field(description='Pass as `cursor`; null at the end.')


# --- the edits ------------------------------------------------------------------------


class SlotEdit(LibraryWire):
    """A change to one slot: swap its photo, set its crop, lock it, or hand it back to the layout."""

    model_config = example(
        slot_id='s1', image_id=None, crop=[0.0, 0.1, 1.0, 0.9], locked=True, reset=False
    )

    slot_id: str
    image_id: str | None = Field(default=None, description='Swap in this photo.')
    crop: UnitBox | None = Field(
        default=None, description="A new crop; its aspect must be the slot's."
    )
    locked: bool | None = None
    reset: bool = Field(
        default=False, description='Lay this slot out again, as if the person had not touched it.'
    )

    @model_validator(mode='after')
    def _one_change(self) -> Self:
        if self.reset and (self.image_id is not None or self.crop is not None or self.locked):
            raise ValueError('`reset` stands alone')
        if not self.reset and self.image_id is None and self.crop is None and self.locked is None:
            raise ValueError('a slot edit changes something')
        return self


class TextEdit(LibraryWire):
    model_config = example(text_id='t1', text='Alfama at dusk')

    text_id: str
    text: StoredText = Field(
        max_length=MAX_TEXT_CHARS, description="Checked against the box's `max_chars` on save."
    )


class PageEdit(LibraryWire):
    """A change to one page; a null `page_id` adds a page of `template_id`."""

    model_config = example(
        page_id='p1',
        template_id=None,
        after_page_id=None,
        remove=False,
        slots=[sample(SlotEdit)],
        texts=[sample(TextEdit)],
    )

    page_id: str | None
    template_id: str | None = Field(default=None, description='Another template for this page.')
    after_page_id: str | None = Field(
        default=None, description='For a new page: it follows this page (null: first).'
    )
    remove: bool = False
    slots: list[SlotEdit] = Field(default_factory=list, max_length=MAX_PAGE_SLOTS)
    texts: list[TextEdit] = Field(default_factory=list, max_length=MAX_PAGE_TEXTS)

    @model_validator(mode='after')
    def _one_act(self) -> Self:
        if self.page_id is None:
            if self.template_id is None or self.remove or self.slots or self.texts:
                raise ValueError('a new page names its `template_id` and nothing else')
        elif self.remove and (self.template_id or self.slots or self.texts):
            raise ValueError('`remove` stands alone')
        return self


class PrintEdit(LibraryWire):
    """``PUT {L}/prints/{print_id}``: answers the new ``PrintDocument``; 409 on an old revision."""

    model_config = example(
        expected_revision=3,
        title=None,
        page_order=None,
        pages=[sample(PageEdit)],
    )

    expected_revision: int = Field(ge=0)
    title: StoredText | None = Field(default=None, min_length=1, max_length=200)
    page_order: list[str] | None = Field(
        default=None, max_length=MAX_EDIT_PAGES, description='Every page id, in the new order.'
    )
    pages: list[PageEdit] = Field(max_length=MAX_EDIT_PAGES)


class PrintRelayout(LibraryWire):
    """``POST {L}/prints/{print_id}/relayout``: answers a ``JobRefWire``."""

    model_config = example(keep_edited=True)

    keep_edited: bool = Field(default=True, description='Keep locked slots and edited texts.')


# --- the candidates of a slot, and the export ------------------------------------------


class PrintCandidate(PhotoTile):
    """A photo that could fill a slot, with its resolution there."""

    model_config = example(
        **sample(PhotoTile),
        ppi=318.0,
        ppi_level='ok',
        ppi_words=RESOLUTION_WORDS['ok'],
    )

    ppi: float = Field(ge=0.0)
    ppi_level: PpiLevel
    ppi_words: str


class PrintCandidates(LibraryResponse):
    """``GET {L}/prints/{print_id}/candidates?page_id=&slot_id=&cursor=``."""

    model_config = example(candidates=[sample(PrintCandidate)], next_cursor=None)

    candidates: list[PrintCandidate] = Field(max_length=MAX_LIST_PAGE)
    next_cursor: str | None = Field(description='Pass as `cursor`; null at the end.')


class PrintOutputStarted(LibraryResponse):
    """``POST {L}/prints/{print_id}/export``."""

    model_config = example(output_id=OUTPUT_ID, job_id=JOB_ID)

    output_id: str
    job_id: str


WIRE_MODELS = collect_wire_models(__name__, globals())
