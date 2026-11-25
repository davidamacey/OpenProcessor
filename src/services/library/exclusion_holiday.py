"""A yearly exclusion rule given by a holiday name: worked out for the library's country when the rule is made.

The rule stores the name and the ``month * 100 + day`` values the holiday falls on in the years
:data:`YEARS_BEHIND` back to :data:`YEARS_AHEAD` ahead (a holiday that moves, like Good Friday, has several), so every
reader of an exclusion rule tests a plain set of days and no reader needs the country. The dates come from the
``holidays`` package (``src/domain/holidays.py``); a library with no holiday country set, a country the package does
not know, or a name the place has no holiday of, refuses the rule by name. Changing the library's holiday country does
not change a rule already made: delete it and make it again.
"""

from __future__ import annotations

import asyncio
import datetime as dt
from typing import TYPE_CHECKING, Any, Final

from src.domain.holidays import UnknownPlaceError, days_of
from src.services.library import settings
from src.services.rejections import rejection


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

YEARS_BEHIND: Final = 29
YEARS_AHEAD: Final = 30
"""Sixty years in all: the longest range ``domain/holidays.py`` computes."""


async def holiday_subject(session: AsyncSession, project: uuid.UUID, name: str) -> dict[str, Any]:
    """The stored subject ``{holiday, days}`` of a yearly rule for the holiday ``name`` (inside ``project_tx``).

    Raises:
        RequestRejectedError: ``422 validation_failed`` when no holiday country is set, the place is unknown to
            the holiday data, or it has no holiday of that name.
    """
    values = await settings.read_values(session, project)
    if values.holiday_country is None:
        raise rejection(
            422,
            'validation_failed',
            'set the library holiday country first (the settings), then name the holiday',
        )
    year = dt.datetime.now(dt.UTC).year
    try:
        found = await asyncio.to_thread(
            days_of,
            values.holiday_country,
            values.holiday_subdivision,
            name,
            year - YEARS_BEHIND,
            year + YEARS_AHEAD,
        )
    except UnknownPlaceError as exc:
        raise rejection(
            422,
            'holiday_place_unsupported',
            f'holidays are not known for {values.holiday_country}: change the holiday country in the settings',
        ) from exc
    if found is None:
        raise rejection(
            422,
            'validation_failed',
            f'{values.holiday_country} has no holiday called {name!r} (see GET holidays for the names)',
        )
    spelled, days = found
    return {'holiday': spelled, 'days': days}
