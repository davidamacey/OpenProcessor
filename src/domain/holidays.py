"""Public holidays of a country (and a subdivision of it) for a range of years.

A pure function over the ``holidays`` package (MIT; https://holidays.readthedocs.io/en/latest/): no table of
dates is kept here. The places a person can pick come from the same package, named with ``pycountry``
(LGPL-2.1; https://github.com/pycountry/pycountry, ISO 3166-1 and ISO 3166-2). Names are asked in English (``language='en_US'``) so the name a person picks for a rule
is the name the list shows, whatever language the server runs in, and observed days (a Sunday holiday moved
to Monday) are left out: a rule hides the holiday itself. Several holidays on one date are separate rows
(``HolidayBase.get_list``).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING

import holidays as holidays_lib
import pycountry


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


@dataclass(frozen=True)
class HolidayPlace:
    """A country or a region the holiday package knows: the code a setting stores and the name a person reads."""

    code: str
    name: str


_USER_ASSIGNED_COUNTRIES = {'XK': 'Kosovo'}
"""Codes the holiday package serves that ISO 3166-1 does not define (Kosovo's is user-assigned)."""


def _by_name(places: list[HolidayPlace]) -> list[HolidayPlace]:
    return sorted(places, key=lambda p: (p.name.casefold(), p.code))


def holiday_countries() -> list[HolidayPlace]:
    """Every country with holidays, by name (``Portugal`` for ``PT``); the package's own aliases of a
    code (``UK`` for ``GB``) are left out."""
    return list(_countries())


@cache
def _countries() -> tuple[HolidayPlace, ...]:
    places = []
    for code in holidays_lib.list_supported_countries(include_aliases=False):
        country = pycountry.countries.get(alpha_2=code)
        name = _USER_ASSIGNED_COUNTRIES.get(code) or (
            getattr(country, 'common_name', None) or country.name if country else code
        )
        places.append(HolidayPlace(code, name))
    return tuple(_by_name(places))


def holiday_regions(country: str) -> list[HolidayPlace]:
    """The regions of ``country`` that have holidays of their own, by name. The name is the package's
    own for the region, else the ISO 3166-2 one, else the code itself (a few regions are coded by name).

    Raises:
        UnknownPlaceError: the package does not know the country.
    """
    codes = holidays_lib.list_supported_countries().get(country)
    if codes is None:
        raise UnknownPlaceError(f'holidays are not known for {country}')
    names = _region_names(country)
    return _by_name([HolidayPlace(code, names.get(code, code)) for code in codes])


def _region_names(country: str) -> dict[str, str]:
    iso = {
        s.code.partition('-')[2]: s.name
        for s in pycountry.subdivisions.get(country_code=country) or []
    }
    package = {
        code: name
        for name, code in getattr(
            holidays_lib.country_holidays(country), 'subdivisions_aliases', {}
        ).items()
        if name != code
    }
    return iso | package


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


DAYS_SEPARATOR = '|'


def holiday_token(name: str, days: list[int]) -> str:
    """The value a smart-album ``holiday`` condition stores for one holiday: its name and, after the separator,
    the ``month * 100 + day`` values it was worked out to when the rule was saved (``Good Friday|403,418``)."""
    return f'{name}{DAYS_SEPARATOR}{",".join(str(d) for d in days)}'


def parse_holiday_token(token: str) -> tuple[str, list[int]]:
    """The name and the days of a stored holiday value.

    Raises:
        ValueError: the value has no days (a rule that was not worked out for a country) or a day that is
            not a ``month * 100 + day``.
    """
    name, separator, tail = token.rpartition(DAYS_SEPARATOR)
    if not separator or not name or not tail:
        msg = f'holiday {token!r} was not worked out for the library country: save the rule again'
        raise ValueError(msg)
    try:
        days = sorted({int(d) for d in tail.split(',')})
    except ValueError as exc:
        msg = f'holiday {name!r} holds days that are not numbers'
        raise ValueError(msg) from exc
    if not days or any(not (1 <= d // 100 <= 12 and 1 <= d % 100 <= 31) for d in days):
        msg = f'holiday {name!r} holds a day that is not a month and a day'
        raise ValueError(msg)
    return name, days


def days_of(
    country: str, subdivision: str | None, name: str, first_year: int, last_year: int
) -> tuple[str, list[int]] | None:
    """The holiday called ``name`` (any letter case) as the place spells it, and the ``month * 100 + day``
    values it falls on in the years, sorted and without repeats (a holiday that moves, like Good Friday, has
    one value for each date it fell on); ``None`` when the place has no holiday of that name.

    Raises:
        UnknownPlaceError: the package does not know the country or the subdivision.
        ValueError: as :func:`holidays_in`.
    """
    wanted = name.strip().casefold()
    found = [
        d
        for d in holidays_in(country, subdivision, first_year, last_year)
        if d.name.casefold() == wanted
    ]
    if not found:
        return None
    return found[0].name, sorted({d.day.month * 100 + d.day.day for d in found})
