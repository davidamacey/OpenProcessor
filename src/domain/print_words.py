"""Every sentence of the print screens and refusals, in plain English (``INTERFACE.md`` section 10).

The frontend fixes none of them: a screen shows what the route serves. Lanes append their own
sentences here; none writes a sentence in a service or a router.
"""

from __future__ import annotations

from typing import Final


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
