"""Public holidays of a country (and a subdivision of it) for a range of years.

A pure function over the ``holidays`` package (MIT; https://holidays.readthedocs.io/en/latest/): no table of
dates is kept here. Names are asked in English (``language='en_US'``) so the name a person picks for a rule
is the name the list shows, whatever language the server runs in, and observed days (a Sunday holiday moved
to Monday) are left out: a rule hides the holiday itself. Several holidays on one date are separate rows
(``HolidayBase.get_list``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import holidays as holidays_lib


if TYPE_CHECKING:
    import datetime as dt


MAX_YEARS = 60
"""The widest range one call computes; a library older than that has no holiday to look up."""
NAME_LANGUAGE = 'en_US'


class UnknownPlaceError(ValueError):
    """The country or the subdivision is not one the holiday package knows."""


@dataclass(frozen=True)
class HolidayDay:
    day: dt.date
    name: str


def holidays_in(
    country: str, subdivision: str | None, first_year: int, last_year: int
) -> list[HolidayDay]:
    """Every holiday of ``country`` (``subdivision`` adds its own) from ``first_year`` to ``last_year``,
    in date order, one row per name.

    Raises:
        UnknownPlaceError: the package does not know the country or the subdivision.
        ValueError: ``last_year`` is before ``first_year`` or the range holds more than :data:`MAX_YEARS` years.
    """
    if last_year < first_year or last_year - first_year + 1 > MAX_YEARS:
        raise ValueError(f'years: from {first_year} to {last_year} is not 1 to {MAX_YEARS} years')
    try:
        found = holidays_lib.country_holidays(
            country,
            subdiv=subdivision,
            years=range(first_year, last_year + 1),
            observed=False,
            language=NAME_LANGUAGE,
        )
    except NotImplementedError as exc:
        raise UnknownPlaceError(str(exc)) from exc
    return [HolidayDay(day, name) for day in sorted(found) for name in found.get_list(day)]
