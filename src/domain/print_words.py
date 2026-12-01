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
    'month_without_photo': 'This month has no photo: choose one for it.',
}

# A library with no holiday country (section 3, fact 8); the sidebar's "Calendars" are event calendars,
# so a document says "printed calendar".
NO_HOLIDAYS_WORDS: Final = (
    'No holidays: this library has no country set, so the printed calendar shows none.'
)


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
# (``native/op_print/src/report.rs``) or by the client's own: what the person reads, no path or name.
ENGINE_ERROR_WORDS: Final[dict[str, str]] = {
    'bad_arguments': 'The print program was started with arguments it cannot read.',
    'bad_document': 'The print file could not be laid out: its description is not valid.',
    'unsupported_version': 'The print file was made by a different version of the app.',
    'unknown_standard': 'The print standard of this file is not one the app can write.',
    'unknown_font': 'A text uses a font the app does not have.',
    'bad_align': 'A text has an alignment the app does not know.',
    'bad_colour': 'A colour in the layout is not valid.',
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
    'profile_missing': 'The colour profile of the print shop is missing, so the file cannot be written.',
    'pdf_failed': 'The print file could not be written.',
    'io': 'The print file could not be saved. Check the free space of the server.',
    'engine_failed': 'The print file could not be written. Try the export again.',
    'timeout': 'The print file took too long to write. Try again with fewer photos.',
    'cancelled': 'The export was cancelled.',
    'unavailable': 'The print program is not installed on this server.',
}


# The export (``INTERFACE.md`` sections 9 and 11): why a job ended, what an output says about itself.

EXPORT_FAILURE_WORDS: Final[dict[str, str]] = {
    'print_changed': 'The print was changed while its file was being made. Export it again.',
    'print_stale_slots': 'A photo of this print can no longer be printed. Swap it, then export again.',
    'print_layout_unreadable': 'The layout of this print could not be read. Lay it out again.',
    'photo_unreadable': 'A photo of this print could not be read. Try the export again.',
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
