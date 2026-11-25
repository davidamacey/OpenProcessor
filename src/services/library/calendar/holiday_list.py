"""``GET {L}/holidays?year=``: the holidays of the country and subdivision the library's settings name.

The settings are read in one short transaction, then the dates are worked out with no transaction open
(``src/domain/holidays.py``). With no country set the answer is an empty list with a null country, so the screen
can say what is missing; a country the holiday package does not know is refused by name.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from src.db.session import project_tx
from src.domain.holidays import UnknownPlaceError, holidays_in
from src.schemas.curation.library_calendar import Holiday, Holidays
from src.services.library import settings
from src.services.rejections import rejection


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


async def holidays_of_year(session: AsyncSession, project: uuid.UUID, year: int) -> Holidays:
    """The holidays of ``year`` for the library's place.

    Raises:
        RequestRejectedError: ``422 holiday_place_unsupported`` when the set country or subdivision is
            not one the holiday package knows.
    """
    async with project_tx(session, project):
        values = await settings.read_values(session, project)
    country, subdivision = values.holiday_country, values.holiday_subdivision
    if country is None:
        return Holidays(country=None, subdivision=None, holidays=[])
    try:
        days = await asyncio.to_thread(holidays_in, country, subdivision, year, year)
    except UnknownPlaceError as exc:
        raise rejection(
            422,
            'holiday_place_unsupported',
            f'holidays are not known for {country}'
            + ('' if subdivision is None else f' / {subdivision}')
            + ': change the holiday country or region in the library settings',
        ) from exc
    return Holidays(
        country=country,
        subdivision=subdivision,
        holidays=[Holiday(date=d.day.isoformat(), name=d.name) for d in days],
    )
