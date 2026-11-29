"""The value of the library's ``place`` filter and of a place list entry: ``country:PT``,
``admin1:PT.14``, ``locality:<geonames_id>`` or, in the place filter and the place list only,
``point:<GERS id>`` (:func:`parse_point_key`; Overture's stable feature id, a UUID, never a row number).

One parser for the filter, the place lists and the suggestions, so a key a list serves is a value
the filter takes. A first-level code is the GeoNames ``admin1`` code (``geo_places.admin1_code``).
"""

from __future__ import annotations

import re
import uuid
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


POINT_PREFIX = 'point:'
_POINT_ID = re.compile(r'^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$')


def point_key(gers_id: uuid.UUID) -> str:
    return f'{POINT_PREFIX}{gers_id}'


def parse_point_key(key: str) -> uuid.UUID | None:
    """The stable id (Overture's GERS id) of a ``point:<uuid>`` key, ``None`` when ``key`` is another kind of
    place key. A point key is a filter value and a place-list key only: it is not a level of
    :func:`parse_place_key`, so a setting or an exclusion that takes a place key still refuses it. Only the
    lower-case hyphenated spelling is a key, so one landmark has one key. Raises ``ValueError`` for ``point:``
    followed by anything else (a row number of an older build is not a key)."""
    if not key.startswith(POINT_PREFIX):
        return None
    rest = key[len(POINT_PREFIX) :]
    if _POINT_ID.match(rest):
        return uuid.UUID(rest)
    msg = f"place: {key!r} is not point:<id> with the landmark's UUID"
    raise ValueError(msg)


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
    'parse_point_key',
    'point_key',
]
