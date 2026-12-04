"""What each details choice of a share lets a person learn about a photo (chapter 15 INTERFACE section 10).

One table of fields per choice, and the one rule that joins a choice with the library's location policy: a
share never serves more than either allows (a library whose policy keeps no position serves none, whatever
its link says). Pure functions over plain values; the reads and the wire models live elsewhere.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, Literal

from src.domain.location_policy import COARSE_DECIMALS
from src.domain.photo_alt import photo_alt
from src.domain.share_words import COARSE, DROP, KEEP


if TYPE_CHECKING:
    import datetime as dt

PlaceLevel = Literal['full', 'town', 'none']

_WITH_DATE: Final = frozenset({KEEP, COARSE, DROP})
_WITH_CAMERA: Final = _WITH_DATE
_WITH_PLACE: Final = frozenset({KEEP, COARSE})
NO_DATE_ALT: Final = 'Photo'
"""The alt text of a photo whose date the choice keeps back."""


def serves_date(details: str) -> bool:
    """Date and time: every choice but ``strip``."""
    return details in _WITH_DATE


def serves_camera(details: str) -> bool:
    """Camera, lens and exposure: every choice but ``strip``."""
    return details in _WITH_CAMERA


def serves_file_name(details: str) -> bool:
    """The file name: ``keep`` only."""
    return details == KEEP


def place_level(details: str, location_policy: str) -> PlaceLevel:
    """How much of where a photo was taken a share may serve: the whole name and position (``full``), the town
    and above with a position rounded to :data:`~src.domain.location_policy.COARSE_DECIMALS` places (``town``) or
    nothing. The library's policy narrows the choice: ``drop`` serves none, ``store_coarse`` serves a town at
    most; an unknown policy fails closed."""
    if details not in _WITH_PLACE or location_policy not in ('store', 'store_coarse'):
        return 'none'
    return 'full' if details == KEEP and location_policy == 'store' else 'town'


def served_position(
    lat: float | None, lon: float | None, level: PlaceLevel
) -> tuple[float, float] | None:
    """The position at ``level``; a position that rounds to (0, 0) is no position."""
    if lat is None or lon is None or level == 'none':
        return None
    if level == 'full':
        return lat, lon
    rounded = (round(lat, COARSE_DECIMALS), round(lon, COARSE_DECIMALS))
    return None if rounded == (0, 0) else rounded


def shared_alt(details: str, taken: dt.datetime | None, town: str | None, level: PlaceLevel) -> str:
    """The alt text of a shared photo: the date and the town where the choice serves them, else just "Photo"."""
    if not serves_date(details):
        return NO_DATE_ALT
    return photo_alt(taken, town if level != 'none' else None)


__all__ = [
    'NO_DATE_ALT',
    'PlaceLevel',
    'place_level',
    'served_position',
    'serves_camera',
    'serves_date',
    'serves_file_name',
    'shared_alt',
]
