"""The value of the library's ``place`` filter and of a place list entry: ``country:PT``,
``admin1:PT.14`` or ``locality:<geonames_id>``.

One parser for the filter, the place lists and the suggestions, so a key a list serves is a value
the filter takes. A first-level code is the GeoNames ``admin1`` code (``geo_places.admin1_code``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal


PlaceLevelName = Literal['country', 'admin1', 'locality']
_COUNTRY = re.compile(r'^[A-Z]{2}$')
_ADMIN1 = re.compile(r'^([A-Z]{2})\.([A-Za-z0-9_-]{1,20})$')
_MAX_GEONAMES_ID = 2**31 - 1


@dataclass(frozen=True)
class PlaceKey:
    """A parsed place key: ``country`` always for the first two levels, ``admin1`` for the second,
    ``geonames_id`` for a town."""

    level: PlaceLevelName
    country: str | None = None
    admin1: str | None = None
    geonames_id: int | None = None

    @property
    def text(self) -> str:
        if self.level == 'country':
            return f'country:{self.country}'
        if self.level == 'admin1':
            return f'admin1:{self.country}.{self.admin1}'
        return f'locality:{self.geonames_id}'


def country_key(code: str) -> str:
    return f'country:{code}'


def admin1_key(country: str, admin1: str) -> str:
    return f'admin1:{country}.{admin1}'


def locality_key(geonames_id: int) -> str:
    return f'locality:{geonames_id}'


def parse_place_key(key: str) -> PlaceKey:
    """The parts of ``key``. Raises ``ValueError`` naming the field for anything else."""
    level, _, rest = key.partition(':')
    if level == 'country' and _COUNTRY.match(rest):
        return PlaceKey('country', country=rest)
    if level == 'admin1':
        found = _ADMIN1.match(rest)
        if found:
            return PlaceKey('admin1', country=found.group(1), admin1=found.group(2))
    if level == 'locality' and rest.isascii() and rest.isdigit():
        number = int(rest)
        if 0 < number <= _MAX_GEONAMES_ID:
            return PlaceKey('locality', geonames_id=number)
    msg = f'place: {key!r} is not country:XX, admin1:XX.code or locality:<id>'
    raise ValueError(msg)


__all__ = [
    'PlaceKey',
    'PlaceLevelName',
    'admin1_key',
    'country_key',
    'locality_key',
    'parse_place_key',
]
