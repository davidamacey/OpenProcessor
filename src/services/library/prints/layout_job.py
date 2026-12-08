"""The body of job kind ``library_print_layout``: the automatic layout of a new print document.

The job reads the photos of the source (``picks_for``, or ``calendar_marks`` for a calendar), the words that go
with them (``words_for``), runs the kind's layout (pure arithmetic in ``src/domain``: no picture is opened)
and stores the result as the document's ``layout`` (``print_layout/1``), its member rows and ``n_photos`` in one
write. Reads and arithmetic hold no transaction: the services it calls open their own, and the write is one
short ``ctx.session()``.

A layout the profile cannot hold (no photo, too few photos for ``min_pages``, a page range no count meets) is
stored as a refusal in the document's ``layout`` (state ``failed``, one served warning) and ends the job with
the same sentence.

The stored layout (``print_layout/1``) holds, per page, its served geometry, its slots (``photo_key`` inside, the
wire id outside), its texts (with ``slot_id``, the slot a text of a photo belongs to, and ``edited``) and its
shapes; the document's ``warnings`` carry their served sentence.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from pydantic import TypeAdapter

from src.core.logging import get_logger
from src.db.repos import print_documents as repo
from src.db.repos.photos import photo_names
from src.db.session import async_session_factory, project_tx
from src.domain import print_words
from src.domain.job_failure import JobFailedError
from src.domain.print_calendar import CalendarMark, layout_calendar
from src.domain.print_geometry import PrintCatalogue, Profile, load_catalogue
from src.domain.print_layout import (
    BookOptions,
    BookPhoto,
    Chapter,
    LayoutWarning,
    Placed,
    PrintLayoutError,
    layout_book,
    load_templates,
    resolution_of,
)
from src.domain.print_sheets import layout_collage, layout_contact_sheet, layout_prints
from src.schemas.curation.library_prints import PrintKind, PrintOptions, PrintSource
from src.services.curation.image_facts import stored_file_name
from src.services.jobs.bound import bound_job_project
from src.services.library import settings as library_settings
from src.services.library.prints import calendar_marks, captions, kept, picks as picks_service
from src.services.library.prints.picks import PrintPick, PrintSourceTooLargeError


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.framing import PhotoSubject
    from src.domain.print_geometry import Page
    from src.tasks.runtime.context import JobContext

logger = get_logger(__name__)

STORED_VERSION: Final = 'print_layout/1'
BOOK_PHOTOS_PER_PAGE: Final = 2
"""Photos a book reads per page it may hold at most: the capacity of the automatic choice."""
BOOK_AUTO_PAGES: Final = 100
"""The pages the automatic choice of a book aims at. Apple Photos books stop at 100 pages and print services
work in the 20 to 100 range, so a year of photos becomes a book a person can look through (the choice once
read ``max_pages`` pairs and made a 720-page book). The profile's maximum stays the hard limit of a book the
person builds or extends by hand; nothing they add is refused for this."""
COLLAGE_CAPACITY: Final = 60
CONTACT_SHEET_CAPACITY: Final = 2_000
MAX_PAGES: Final = 1_000
"""The most pages one file holds (the print program's limit)."""
LAYOUT_FAILED_CODE: Final = 'print_layout_failed'
WEEKDAY: Final = {'monday': 0, 'saturday': 5, 'sunday': 6}
_OPTIONS: Final = TypeAdapter(PrintOptions)
_KIND: Final = TypeAdapter(PrintKind)
_SLOT_OF_TEXT: Final = re.compile(r'^(?P<page>.+)-(?:file_name|date)(?P<n>\d+)$')
_TEMPLATE_TEXT: Final = re.compile(r'^(?P<page>.+)-t(?P<n>\d+)$')


@dataclass(frozen=True)
class Laid:
    """The result of a layout: the stored form, the photos it holds and the title the source gives."""

    layout: dict[str, Any]
    photo_keys: tuple[int, ...]
    title: str


def source_of(body: Mapping[str, Any]) -> PrintSource:
    """The :class:`PrintSource` a document stores as ``source_body``."""
    return PrintSource.model_validate(body)


def options_of(body: Mapping[str, Any]) -> PrintOptions:
    """The options a document stores, as their model."""
    return _OPTIONS.validate_python(body)


def capacity_of(kind: str, profile: Profile, size_count: int) -> int:
    """How many photos a document of ``kind`` reads at most: the automatic choice picks that many from a
    larger source."""
    if kind == 'book':
        pages = min(profile.max_pages, max(BOOK_AUTO_PAGES, profile.min_pages))
        return pages * BOOK_PHOTOS_PER_PAGE
    if kind == 'prints':
        return max(1, MAX_PAGES // max(1, size_count))
    return COLLAGE_CAPACITY if kind == 'collage' else CONTACT_SHEET_CAPACITY


def book_photo(pick: PrintPick, words: captions.PrintWords, chapter_titles: bool) -> BookPhoto:
    """A pick as the layout reads it: its subject, its chapter and its caption (the memory's own, else the
    place and the day in words)."""
    chapter = (
        Chapter(pick.chapter, pick.chapter_title, words.chapter_captions.get(pick.chapter))
        if chapter_titles and pick.chapter_title
        else None
    )
    said = words.photos.get(pick.photo_key)
    place = None if said is None else said.place
    if pick.caption:
        caption: str | None = pick.caption
    else:
        caption = None if said is None else ', '.join(w for w in (said.place, said.day) if w)
    return BookPhoto(pick.photo_key, pick.subject, chapter, caption or None, pick.sharpness, place)


def _warning(w: LayoutWarning) -> dict[str, Any]:
    return {
        'code': f'print_{w.code}',
        'sentence': print_words.WARNING_WORDS[w.code],
        'page_id': w.page_id,
        'slot_id': w.slot_id,
    }


def _owner_slot(page: Page, text_id: str) -> str | None:
    """The slot a text of a page came from (a caption, a file name, a date), else ``None``."""
    if (m := _SLOT_OF_TEXT.match(text_id)) is not None:
        return f'{m["page"]}-s{m["n"]}'
    if (m := _TEMPLATE_TEXT.match(text_id)) is None:
        return None
    template = next((t for t in load_templates() if t.template_id == page.template_id), None)
    index = int(m['n'])
    if template is None or index >= len(template.texts):
        return None
    slot = template.texts[index].for_slot
    return None if slot is None else f'{m["page"]}-s{slot}'


def stored_slot(
    slot_id: str, key: int, placed: Placed, subject: PhotoSubject, *, locked: bool
) -> dict[str, Any]:
    """A slot of the stored layout for ``key`` placed as ``placed``: its crop, its fit, its resolution."""
    ppi, level, asked = resolution_of(BookPhoto(key, subject), placed)
    return {
        'slot_id': slot_id,
        'box_mm': list(placed.box),
        'photo_key': key,
        'crop': list(placed.crop),
        'fit': placed.fit,
        'locked': locked,
        'ppi': ppi,
        'ppi_level': level,
        'ladder_px': asked,
    }


def stored_page(page: Page) -> dict[str, Any]:
    """One domain page as the stored layout holds it."""
    f = page.frame
    return {
        'page_id': page.page_id,
        'role': page.role,
        'template_id': page.template_id,
        'side': f.side,
        'trim_mm': [f.trim_w_mm, f.trim_h_mm],
        'bleed_mm': f.bleed_mm,
        'safe_mm': f.safe_mm,
        'gutter_mm': f.gutter_mm,
        'slots': [
            {
                'slot_id': s.slot_id,
                'box_mm': list(s.box_mm),
                'photo_key': s.photo_key,
                'crop': list(s.crop),
                'fit': s.fit,
                'locked': s.locked,
                'ppi': s.ppi,
                'ppi_level': s.ppi_level,
                'ladder_px': s.ladder_px,
            }
            for s in page.slots
        ],
        'texts': [
            {
                'text_id': t.text_id,
                'role': t.role,
                'text': t.text,
                'box_mm': list(t.box_mm),
                'size_pt': t.size_pt,
                'min_size_pt': t.min_size_pt,
                'font': t.font,
                'align': t.align,
                'colour': t.colour,
                'editable': t.editable,
                'max_chars': t.max_chars,
                'slot_id': _owner_slot(page, t.text_id),
                'edited': False,
            }
            for t in page.texts
        ],
        'shapes': [
            {'box_mm': list(s.box_mm), 'fill': s.fill, 'stroke': s.stroke, 'stroke_pt': s.stroke_pt}
            for s in page.shapes
        ],
    }


def stored_layout(
    pages: Sequence[Page], warnings: Sequence[dict[str, Any]]
) -> tuple[dict[str, Any], tuple[int, ...]]:
    """The stored layout of ``pages`` with ``warnings`` and the photos it holds, in first-use order."""
    stored = [stored_page(p) for p in pages]
    keys = list(dict.fromkeys(s['photo_key'] for p in stored for s in p['slots']))
    cover = next((s['photo_key'] for p in stored for s in p['slots']), None)
    layout = {
        'version': STORED_VERSION,
        'cover_photo_key': cover,
        'warnings': list(warnings),
        'pages': stored,
    }
    return layout, tuple(keys)


def refusal(code: str, sentence: str) -> dict[str, Any]:
    """The layout of a document that has none: one served warning that says why."""
    return {
        'version': STORED_VERSION,
        'cover_photo_key': None,
        'warnings': [{'code': code, 'sentence': sentence, 'page_id': None, 'slot_id': None}],
        'pages': [],
    }


class LayoutRefusedError(Exception):
    """The source or the profile cannot give a document: ``code`` is the served refusal."""

    def __init__(self, code: str, sentence: str) -> None:
        super().__init__(sentence)
        self.code = code
        self.sentence = sentence


def _book_layout(
    picks: Sequence[PrintPick], words: captions.PrintWords, options: Any, profile: Profile,
    catalogue: PrintCatalogue, page_size_id: str, title: str,
) -> tuple[Sequence[Page], list[LayoutWarning]]:  # fmt: skip
    photos = [book_photo(p, words, True) for p in picks]
    cover = next((x for p, x in zip(picks, photos, strict=True) if p.cover), None)
    book = layout_book(
        photos,
        profile,
        catalogue.page_size(page_size_id),
        BookOptions(
            title=title,
            subtitle=words.subtitle,
            period=words.period or None,
            captions=options.captions,
            cover_photo=cover,
        ),
    )
    return book.pages, list(book.warnings)


async def _calendar_layout(
    session: AsyncSession,
    project: uuid.UUID,
    source: PrintSource,
    options: Any,
    profile: Profile,
    catalogue: PrintCatalogue,
    page_size_id: str,
    title: str | None,
    old: Mapping[str, Any] | None,
) -> tuple[Sequence[Page], list[LayoutWarning], list[dict[str, Any]], str, list[PrintPick]]:
    marks = await calendar_marks.calendar_marks(
        session,
        project,
        source,
        year=options.year,
        start_month=options.start_month,
        with_holidays=options.holidays,
        with_birthdays=options.birthdays,
    )
    if old is not None:
        marks = await kept.with_locked_months(session, project, marks, old)
    month_picks = list(marks.month_photos.values())
    said = await captions.words_for(session, project, source, month_picks, title=title)
    async with project_tx(session, project):
        values = await library_settings.read_values(session, project)
    by_month = {ym: book_photo(p, said, False) for ym, p in marks.month_photos.items()}
    mark_rows = [
        *(
            CalendarMark(m.day.month, m.day.day, 'holiday', m.text, m.day.year, m.shorter)
            for m in marks.holidays
        ),
        *(
            CalendarMark(m.day.month, m.day.day, 'birthday', m.text, m.day.year, m.shorter)
            for m in marks.birthdays
        ),
    ]
    first = next((by_month[ym] for ym in marks.months if ym in by_month), None)
    calendar = layout_calendar(
        options.year,
        options.start_month,
        None if options.week_starts is None else WEEKDAY[options.week_starts],
        by_month,
        mark_rows,
        profile,
        catalogue.page_size(page_size_id),
        title=said.title or print_words.KIND_WORDS['calendar'][0],
        cover_photo=first,
        holiday_country=values.holiday_country,
    )
    extra = (
        []
        if marks.holidays_note is None or not options.holidays
        else [
            {
                'code': 'print_no_holiday_country',
                'sentence': marks.holidays_note,
                'page_id': None,
                'slot_id': None,
            }
        ]
    )
    return calendar.pages, list(calendar.warnings), extra, said.title, month_picks


async def _names(
    session: AsyncSession, project: uuid.UUID, picks: Sequence[PrintPick]
) -> list[str | None]:
    async with project_tx(session, project):
        found = await photo_names(session, project, [p.photo_key for p in picks])
    return [stored_file_name(*found[p.photo_key]) if p.photo_key in found else None for p in picks]


async def _picked_layout(
    session: AsyncSession,
    project: uuid.UUID,
    kind: PrintKind,
    source: PrintSource,
    options: Any,
    profile: Profile,
    catalogue: PrintCatalogue,
    page_size_id: str,
    title: str | None,
    old: Mapping[str, Any] | None,
) -> tuple[Sequence[Page], list[LayoutWarning], list[dict[str, Any]], str, list[PrintPick]]:
    """A book, prints, a collage or a contact sheet of the photos ``picks_for`` gives."""
    sizes = len(options.size_ids) if kind == 'prints' else 1
    picks = await picks_service.picks_for(
        session, project, source, kind, capacity_of(kind, profile, sizes)
    )
    if old is not None:
        picks = await kept.with_locked(session, project, picks, old)
    if not picks:
        raise LayoutRefusedError('print_source_empty', print_words.SOURCE_EMPTY)
    words = await captions.words_for(session, project, source, picks, title=title)
    pages, found = await _sheet_layout(
        session, project, kind, picks, words, options, profile, catalogue, page_size_id,
        words.title or print_words.KIND_WORDS[kind][0],
    )  # fmt: skip
    return pages, found, [], words.title, picks


async def lay_out(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    kind: PrintKind,
    source: PrintSource,
    options: Any,
    profile_id: str,
    page_size_id: str,
    title: str | None,
    old: Mapping[str, Any] | None = None,
) -> Laid:
    """The layout of a document. The session is not inside a transaction. ``old`` is the stored layout a
    relayout that keeps the person's edits starts from (see :mod:`kept`).

    Raises:
        LayoutRefusedError: no photo, too few or too many for the profile, or a page range no count meets.
    """
    catalogue = load_catalogue()
    profile = catalogue.profile(profile_id)
    try:
        if kind == 'calendar':
            made = await _calendar_layout(
                session, project, source, options, profile, catalogue, page_size_id, title, old
            )
        else:
            made = await _picked_layout(
                session,
                project,
                kind,
                source,
                options,
                profile,
                catalogue,
                page_size_id,
                title,
                old,
            )
    except PrintSourceTooLargeError as exc:
        raise LayoutRefusedError(exc.code, exc.sentence) from exc
    except PrintLayoutError as exc:
        raise LayoutRefusedError(exc.code, exc.sentence) from exc
    pages, found, extra, said_title, used = made
    if len(pages) > MAX_PAGES:
        raise LayoutRefusedError(
            'print_too_many_photos', print_words.too_many_photos(len(pages), MAX_PAGES)
        )
    layout, keys = stored_layout(pages, [*(_warning(w) for w in found), *extra])
    if old is not None:
        subjects = {p.photo_key: p.subject for p in used}
        layout = kept.merge_kept(layout, old, subjects, stored_slot)
    return Laid(layout, keys, said_title or print_words.KIND_WORDS[kind][0])


async def _sheet_layout(
    session: AsyncSession,
    project: uuid.UUID,
    kind: str,
    picks: Sequence[PrintPick],
    words: captions.PrintWords,
    options: Any,
    profile: Profile,
    catalogue: PrintCatalogue,
    page_size_id: str,
    title: str,
) -> tuple[Sequence[Page], list[LayoutWarning]]:
    if kind == 'book':
        return _book_layout(picks, words, options, profile, catalogue, page_size_id, title)
    photos = [book_photo(p, words, False) for p in picks]
    if kind == 'prints':
        prints = layout_prints(photos, catalogue, options.size_ids, options.border_mm)
        return prints.pages, list(prints.warnings)
    page_size = catalogue.page_size(page_size_id)
    if kind == 'collage':
        collage = layout_collage(photos, profile, page_size)
        return collage.pages, list(collage.warnings)
    names = await _names(session, project, picks) if options.file_names else None
    days: list[dt.date | None] | None = [p.taken.date() for p in picks] if options.dates else None
    sheet = layout_contact_sheet(
        photos, profile, page_size, options.columns, names, days, title=title
    )
    return sheet.pages, list(sheet.warnings)


async def run(ctx: JobContext) -> dict[str, Any]:
    """Lay out the document named by ``params['print_id']`` in the job's project."""
    print_id = uuid.UUID(str(ctx.params['print_id']))
    async with bound_job_project(ctx) as project:
        async with ctx.session() as session:
            row = await repo.load_document(session, project, print_id)
        if row is None or row.state != 'laying_out':
            return {'skipped': 'the document was deleted or is not waiting for a layout'}
        try:
            async with async_session_factory()() as session:
                laid = await lay_out(
                    session,
                    project,
                    kind=_KIND.validate_python(row.kind),
                    source=source_of(row.source_body),
                    options=options_of(row.options),
                    profile_id=row.profile_id,
                    page_size_id=row.page_size_id,
                    title=row.title or None,
                    old=row.layout
                    if ctx.params.get('keep_edited') and row.layout.get('pages')
                    else None,
                )
        except LayoutRefusedError as refused:
            await _fail(ctx, row.print_key, refused.code, refused.sentence)
            raise JobFailedError(refused.code, refused.sentence) from refused
        except Exception:
            await _fail(ctx, row.print_key, LAYOUT_FAILED_CODE, print_words.LAYOUT_FAILED)
            raise
        return await _store(ctx, project, row, laid)


async def _fail(ctx: JobContext, print_key: int, code: str, sentence: str) -> None:
    """The document is not waiting any more: a draft again when it had a layout, else failed with the reason."""
    async with ctx.session() as session:
        await repo.fail_layout(
            session, print_key, refusal_layout=json.dumps(refusal(code, sentence))
        )


async def _store(
    ctx: JobContext, project: uuid.UUID, row: repo.DocumentRow, laid: Laid
) -> dict[str, Any]:
    async with ctx.session() as session:
        written = await repo.finish_layout(
            session,
            row.print_key,
            layout=json.dumps(laid.layout, separators=(',', ':')),
            n_photos=len(laid.photo_keys),
            title=laid.title,
        )
        if written is None:
            return {'skipped': 'the document was deleted while it was laid out'}
        await repo.replace_members(session, project, row.print_key, laid.photo_keys)
    pages = len(laid.layout['pages'])
    logger.info('print_layout', job_id=str(ctx.job_id), pages=pages, photos=len(laid.photo_keys))
    return {'pages': pages, 'photos': len(laid.photo_keys), 'revision': written}
