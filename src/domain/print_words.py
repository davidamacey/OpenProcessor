"""Every sentence of the print screens and refusals, in plain English (``INTERFACE.md`` section 10).

The frontend fixes none of them: a screen shows what the route serves. Lanes append their own
sentences here; none writes a sentence in a service or a router.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from src.domain.date_words import day_words, month_words


if TYPE_CHECKING:
    import datetime as dt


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
