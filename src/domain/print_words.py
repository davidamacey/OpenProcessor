"""Every sentence of the print screens and refusals, in plain English (``INTERFACE.md`` section 10).

The frontend fixes none of them: a screen shows what the route serves. Lanes append their own
sentences here; none writes a sentence in a service or a router.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from src.domain.date_words import day_words, month_words


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Sequence


# The resolution levels of a slot (section 6, rule 4), keyed by the level the wire serves.
RESOLUTION_WORDS: Final[dict[str, str]] = {
    'ok': 'Prints sharp at this size.',
    'soft': 'May look soft at this size.',
    'low': 'Too small to print sharp here: choose a smaller slot or another photo.',
}


# What the layout did that the person may want to see (``LayoutWarning.code`` of ``print_layout``).
WARNING_WORDS: Final[dict[str, str]] = {
    'photo_shown_whole': 'Shown whole: no crop of this shape keeps every face inside the page.',
    'caption_moved': 'A caption moved so that it does not cover a face.',
    'caption_dropped': 'A caption was left out: both places for it would cover a face.',
    'text_shortened': 'A text was shortened to fit its box.',
    'marks_hidden': 'Some days have more holidays or birthdays than their box holds: the rest are left out.',
    'month_without_photo': 'This month has no photo: choose one for it.',
}


def _photos(n_photos: int) -> str:
    return f'{n_photos} photo' + ('' if n_photos == 1 else 's')


def too_few_photos(n_photos: int, max_pages: int, min_pages: int, page_step: int) -> str:
    """The refusal ``print_too_few_photos``: the book would have fewer pages than the print shop takes."""
    steps = f' (in steps of {page_step})' if page_step > 1 else ''
    return (
        f'This book needs at least {min_pages} pages{steps}, and {_photos(n_photos)} make at most '
        f'{max_pages}. Choose more photos or another print shop.'
    )


def too_many_photos(n_photos: int, max_pages: int) -> str:
    """The refusal ``print_too_many_photos``: the book would have more pages than the print shop takes."""
    return (
        f'This print shop takes at most {max_pages} pages, and {_photos(n_photos)} need more. '
        'Choose fewer photos or another print shop.'
    )


# The words of the sources (section 10): what a title page, a chapter page and a refusal say.

SELECTED_PHOTOS_TITLE: Final = 'Selected photos'


def period_words(start: dt.date, end: dt.date) -> str:
    """The days a print covers in words: "June 14, 2019", "June 10 to June 24, 2019" inside a year,
    "December 30, 2019 to January 2, 2020" across two."""
    if start == end:
        return day_words(start)
    if start.year == end.year:
        return f'{day_words(start, with_year=False)} to {day_words(end)}'
    return f'{day_words(start)} to {day_words(end)}'


def chapter_title(first: dt.date, last: dt.date) -> str:
    """The title of a chapter of a range or a selection, never a model's words: its day when it lies on
    one day, else its first month."""
    if first == last:
        return day_words(first)
    return month_words(first.year, first.month)


def chapter_summary(n_photos: int, places: Sequence[str]) -> str:
    """What a chapter page says under a date when the chapter has no words of its own: how many photos it
    holds and where, "12 photos in Lisbon and Sintra" (at most three towns, the places with most photos
    first)."""
    if not places:
        return _photos(n_photos)
    named = ', '.join(places[:-1]) + ' and ' + places[-1] if len(places) > 1 else places[0]
    return f'{_photos(n_photos)} in {named}'


def source_too_large(limit: int) -> str:
    """The refusal of a source with more photos than the choice reads."""
    return (
        f'This source holds more than {limit:,} photos. '
        'Choose a shorter range, a smaller selection or an album.'
    )


NO_HOLIDAY_COUNTRY: Final = (
    'No holidays are shown: the library has no holiday country. '
    'Choose one in the library settings and make the calendar again.'
)


def birthday_text(name: str) -> str:
    """The text of a person's birthday in a day of a printed calendar."""
    return f"{name}'s birthday"


def birthday_shorter(name: str) -> tuple[str, ...]:
    """Shorter forms of ``birthday_text(name)`` for a narrow day cell: the first name with "'s birthday", then
    the first name alone (the forms that equal the full text are left out)."""
    first = name.split(maxsplit=1)[0] if name.split() else name
    forms = (birthday_text(first), first)
    return tuple(f for f in forms if f != birthday_text(name))


def calendar_period_words(year: int, start_month: int) -> str:
    """The period of a printed calendar for its cover: "2027", or "September 2027 to August 2028" when it
    does not start in January."""
    if start_month == 1:
        return str(year)
    return f'{month_words(year, start_month)} to {month_words(year + 1, start_month - 1)}'


def page_number_words(number: int, total: int) -> str:
    """The page number of a contact sheet's header: "Page 2 of 5"."""
    return f'Page {number} of {total}'


# Why the print program (``op-print``) refused or failed, keyed by the code it prints
# (``engine/crates/op_print/src/report.rs``) or by the client's own: what the person reads, no path or name.
ENGINE_ERROR_WORDS: Final[dict[str, str]] = {
    'bad_arguments': 'The print program was started with arguments it cannot read.',
    'bad_document': 'The print file could not be laid out: its description is not valid.',
    'unsupported_version': 'The print file was made by a different version of the app.',
    'unknown_standard': 'The print standard of this file is not one the app can write.',
    'unknown_font': 'A text uses a font the app does not have.',
    'bad_align': 'A text has an alignment the app does not know.',
    'bad_colour': 'A color in the layout is not valid.',
    'bad_geometry': 'A box or page size in the layout is not valid.',
    'bad_timestamp': 'The creation time of the file is not valid.',
    'limit_pages': 'This print has more pages than one file can hold.',
    'limit_images': 'This print has more photos than one file can hold.',
    'limit_image_bytes': 'The photos of this print are too large for one file. Choose fewer photos.',
    'limit_text_chars': 'A text on a page is too long.',
    'bad_path': 'A photo file of this print could not be used safely.',
    'image_missing': 'A photo of this print could not be found. Try the export again.',
    'image_invalid': 'A photo of this print is not a picture the print file can hold.',
    'image_aspect': 'A photo does not fit its place on the page. Lay the page out again.',
    'font_missing': 'The fonts of the app are missing, so the file cannot be written.',
    'font_invalid': 'A font of the app is damaged, so the file cannot be written.',
    'profile_missing': 'The color profile of the print shop is missing, so the file cannot be written.',
    'pdf_failed': 'The print file could not be written.',
    'io': 'The print file could not be saved. Check the free space of the server.',
    'engine_failed': 'The print file could not be written. Try the export again.',
    'timeout': 'The print file took too long to write. Try again with fewer photos.',
    'cancelled': 'The export was canceled.',
    'unavailable': 'The print program is not installed on this server.',
}


# The kinds as the create dialog names them. The sidebar's "Calendars" are event calendars, so a document
# says "printed calendar".
KIND_WORDS: Final[dict[str, tuple[str, str]]] = {
    'book': ('Photo book', 'Pages of your photos in order, with titles and captions.'),
    'calendar': (
        'Printed calendar',
        'Twelve months, each with a photo, its holidays and the birthdays of people you named.',
    ),
    'prints': ('Prints', 'Each photo at the print sizes you choose, ready for a photo lab.'),
    'collage': ('Collage', 'Many photos together on one page.'),
    'contact_sheet': ('Contact sheet', 'Every photo small, with its file name and date.'),
}

_STANDARD_WORDS: Final = {'pdf_x4': 'PDF/X-4 for print shops', 'pdf_plain': 'Plain PDF'}


def profile_summary(standard: str, bleed_mm: float) -> str:
    """One sentence naming what the file is and its bleed: "PDF/X-4 for print shops, 3 mm bleed"."""
    bleed = 'no bleed' if bleed_mm == 0 else f'{bleed_mm:g} mm bleed'
    return f'{_STANDARD_WORDS[standard]}, {bleed}'


SOURCE_EMPTY: Final = 'There are no photos to print here: every photo of this source is hidden, in the trash or left out.'
LAYOUT_FAILED: Final = 'The pages could not be laid out. Try again in a moment.'


def unknown_choice(what: str, name: str) -> str:
    """The refusal ``print_choice_unknown``: ``what`` is "profile", "page size" or "print size"."""
    return f'This library has no {what} named {name!r}.'


def kind_not_in_profile(profile: str, kind: str) -> str:
    """The refusal ``print_kind_not_in_profile``."""
    return f'{profile} does not print a {kind.lower()}. Choose another print shop or another kind.'


def size_not_in_profile(profile: str, size: str) -> str:
    """The refusal ``print_choice_unknown`` for a page size the profile does not take."""
    return f'{profile} does not take the page size {size}. Choose one of its sizes.'


SLOT_STALE: Final = 'A photo of this page can no longer be printed.'
LAYING_OUT: Final = 'The pages are being laid out. Try again when they are ready.'
NOT_A_DRAFT: Final = 'This document has no pages to change: lay it out again first.'
REVISION_CONFLICT: Final = 'This document changed since you opened it. Reload it and try again.'
PHOTO_NOT_ALLOWED: Final = 'That photo cannot be printed: it is hidden, in the trash or left out.'
NO_PHOTOS_LEFT: Final = 'There are no more photos of this source to put on a new page.'
PAGES_KEPT: Final = 'The pages of this kind of document are as they were made and cannot be added, removed or moved.'
COVER_KEPT: Final = 'The cover and the back page of a book cannot be removed.'
CAPTION_DROPPED: Final = 'A caption was left out: both places for it would cover a face.'
NOT_EDITABLE: Final = 'That text cannot be changed.'
PAGE_ORDER: Final = 'Give every page of the document once, in the order you want.'


def no_such(what: str, name: str) -> str:
    """The 404-style refusal of an edit that names a page, a photo place, a text or a layout that is not there."""
    return f'This document has no {what} {name!r}.'


def template_photos(wants: int, has: int) -> str:
    """A page layout that holds another number of photos than the page has."""
    return f'That page layout holds {wants} photos and this page holds {has}.'


def crop_aspect(want: float, got: float) -> str:
    """The refusal ``print_crop_aspect``: a crop whose shape is not its place's."""
    return (
        f'That crop is not the shape of its place on the page: it should be {want:.2f} times as wide '
        f'as it is high, and it is {got:.2f}.'
    )


def cut_face(where: str) -> str:
    """The refusal ``print_cut_face``; ``where`` says what would cut it."""
    return f'That would cut a face at {where}. Choose a different crop or leave the photo as it is.'


CUT_BY_EDGE: Final = 'the edge of its place on the page'
CUT_BY_MARGIN: Final = 'the margin or the part of the page that is trimmed'
CUT_BY_TEXT: Final = 'a text'


def text_too_long(max_chars: int) -> str:
    """The refusal ``print_text_too_long``."""
    return f'That text is too long for its place: it holds at most {max_chars} characters.'


def page_range(pages: int, low: int, high: int, step: int) -> str:
    """The refusal ``print_page_range``: the edit would leave a count of pages the print shop does not take."""
    steps = f' in steps of {step}' if step > 1 else ''
    return f'The book would have {pages} pages; this print shop takes {low} to {high}{steps}.'


LAYOUT_JOB: Final = 'Laying out the pages'


# The export (``INTERFACE.md`` sections 9 and 11): why a job ended, what an output says about itself.

EXPORT_FAILURE_WORDS: Final[dict[str, str]] = {
    'print_changed': 'The print was changed while its file was being made. Export it again.',
    'print_stale_slots': 'A photo of this print can no longer be printed. Swap it, then export again.',
    'print_layout_unreadable': 'The layout of this print could not be read. Lay it out again.',
    'photo_unreadable': 'A photo of this print could not be read. Try the export again.',
    'redaction_pending': 'A photo of this print is still being checked for faces and plates. Export it again in a few minutes.',
    'redaction_unreadable': 'A photo of this print could not be prepared with faces and plates covered. Try the export again.',
    'engine_busy': 'The photo engine was too busy to cut the pictures. Try again in a moment.',
    'out_of_space': 'There is no space left to write the file. Free some space on the server and try again.',
    'store_unavailable': 'The file store could not be reached. Try again in a moment.',
    'export_failed': 'The export did not finish. Try it again.',
    'cancelled': ENGINE_ERROR_WORDS['cancelled'],
}


OUTPUT_STALE: Final = (
    'A photo of this print can no longer be printed, so its file was taken away. '
    'Swap the photo, then export again.'
)
OUTPUT_SWEPT: Final = 'This file was removed to free space. Export the print again.'


def stale_slots(pages: Sequence[int]) -> str:
    """The refusal ``print_stale_slots``: the pages (1-based) that hold a photo that can no longer be printed."""
    where = ', '.join(str(p) for p in pages)
    word = 'page' if len(pages) == 1 else 'pages'
    return f'Photos on {word} {where} can no longer be printed. Swap them first, then export again.'


def warnings_capped(shown: int, total: int) -> str:
    """The sentence under a warnings list that holds only the first ones."""
    return f'Showing the first {shown:,} of {total:,} notes.'


def too_large(pages: int, images: int, max_pages: int, max_images: int) -> str:
    """The refusal ``print_too_large``: more pages or pictures than one file can hold."""
    parts = []
    if pages > max_pages:
        parts.append(f'{pages:,} pages (at most {max_pages:,})')
    if images > max_images:
        parts.append(f'{images:,} photos (at most {max_images:,})')
    return f'This print has {" and ".join(parts)}. Remove some pages or photos, then export again.'


# What the program or the layout reported, by the code an output's ``report`` stores.
EXPORT_WARNING_WORDS: Final[dict[str, str]] = {
    'print_resolution_soft': RESOLUTION_WORDS['soft'],
    'print_resolution_low': RESOLUTION_WORDS['low'],
    'print_text_shrunk': 'A text was set smaller to fit its box.',
    'print_text_cut': 'A text was cut short to fit its box.',
    'print_glyph_missing': 'Some characters of a text cannot be printed with the fonts of the app and were left out.',
}

# What the export routes say when there is nothing to start or to send.
PRINT_NOT_FOUND: Final = 'There is no such print in this library.'
NOT_EXPORTABLE: Final = (
    'This print is still being laid out or could not be laid out, so it cannot be exported.'
)
NO_OUTPUT_YET: Final = 'This print has not been exported yet.'
OUTPUT_NOT_READY: Final = 'The file of this print is not written yet.'
