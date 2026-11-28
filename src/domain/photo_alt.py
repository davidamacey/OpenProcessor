"""The served alt text of a photo tile: its date, its time and, when known, its place.

The time is in the name so two photos of one day are told apart by a screen reader and in a tooltip."""

from __future__ import annotations

import datetime as dt

from src.domain.date_words import day_words, time_words


def photo_alt(taken_local: dt.datetime | None, locality: str | None) -> str:
    """The alt text: "Photo of June 14, 2019 at 6:22:05 PM in Lisbon"; no place, no " in ..."; a
    time of exactly midnight is a date with no clock time and is not stated; "Photo with no date"
    with no date (a place is named only beside a date)."""
    if taken_local is None:
        return 'Photo with no date'
    words = f'Photo of {day_words(taken_local)}'
    if taken_local.time() != dt.time():
        words += f' at {time_words(taken_local)}'
    place = (locality or '').strip()
    return f'{words} in {place}' if place else words


__all__ = ['photo_alt']
