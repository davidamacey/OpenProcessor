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
