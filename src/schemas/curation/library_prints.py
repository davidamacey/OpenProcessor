"""Wire models of chapter 12: printed books, calendars, prints, collages and contact sheets.

Spec: chapter 12's ``INTERFACE.md`` sections 5, 6, 10, 11 and 12 (the stored document, the layout
rules, the served words, the routes and these models). Ids are wire ids, never integer keys; every
geometry is in millimetres from the top-left corner of the trim box (a slot's ``crop`` is a
normalised rectangle of the oriented photo); every colour is opaque ``#rrggbb`` (no alpha: the shops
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
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, Field, model_validator

from src.schemas.curation.library_organise import (
    ALBUM_ID,
    LibraryResponse,
    LibrarySelection,
    LibraryWire,
    collect_wire_models,
    example,
    examples,
    sample,
)


PrintKind = Literal['book', 'calendar', 'prints', 'collage', 'contact_sheet']
PrintSourceKind = Literal['memory', 'album', 'range', 'selection']
PageRole = Literal['cover', 'title', 'chapter', 'photos', 'month', 'sheet', 'back']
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
PrintStandard = Literal['pdf_x4', 'pdf_plain']
CoverPages = Literal['none', 'first_last']
FirstPageSide = Literal['right', 'any']
WeekStart = Literal['monday', 'sunday', 'saturday']

MAX_PRINT_SIZES = 12

PRINT_ID = '01934f2e-7b1c-7a3d-8e52-4c0d9a6b1f10'
JOB_ID = 'f8b0d2e4-6a7c-4b13-9e5f-7a9c1d3e5fba'
MEMORY_ID = '2c7e9a40-8f1b-4d63-a0b5-3e6d1c9f8a72'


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
UnitBox = Annotated[list[float], _FOUR, AfterValidator(_unit_box)]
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

    model_config = example(box=[0.0, 0.0, 1.0, 0.8])

    box: UnitBox


class TemplateText(LibraryResponse):
    """A text box of a template, as fractions of the live area."""

    model_config = example(role='caption', box=[0.0, 0.84, 1.0, 1.0], max_chars=80)

    role: TextRole
    box: UnitBox
    max_chars: int = Field(ge=1)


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
    title: str | None = Field(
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


WIRE_MODELS = collect_wire_models(__name__, globals())
