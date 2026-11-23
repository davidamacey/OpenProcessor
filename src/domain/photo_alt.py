"""The served alt text of a photo tile: its date and, when known, its place."""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    import datetime as dt

_MONTHS = (
    'January', 'February', 'March', 'April', 'May', 'June',
    'July', 'August', 'September', 'October', 'November', 'December',
)  # fmt: skip


def photo_alt(taken_local: dt.datetime | None, locality: str | None) -> str:
    """The alt text: "Photo of 14 June 2019 in Lisbon"; "Photo of 14 June 2019" with no place;
    "Photo with no date" with no date (a place is named only beside a date)."""
    if taken_local is None:
        return 'Photo with no date'
    day = f'{taken_local.day} {_MONTHS[taken_local.month - 1]} {taken_local.year}'
    place = (locality or '').strip()
    return f'Photo of {day} in {place}' if place else f'Photo of {day}'


__all__ = ['photo_alt']
