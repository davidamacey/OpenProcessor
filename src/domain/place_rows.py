"""The rows the place-data loader hands to the repository: one typed shape for both ends.

``src/services/library/places_load.py`` builds them from the GeoNames files and
``src/db/repos/library_places.py`` writes them, so a field added on one side and not the other fails the type
check instead of the load. The field order is the column order of the insert each row feeds.
"""

from __future__ import annotations

from typing import Final, Literal, NamedTuple


AliasSource = Literal['curated', 'geonames']
CURATED: Final = 'curated'
"""A name from ``examples/place_aliases.json``: a person wrote it down, with its source."""
GEONAMES: Final = 'geonames'
"""A name from GeoNames' ``alternateNamesV2``."""


class GeoRow(NamedTuple):
    """One ``geo_places`` row; ``parent`` is the town a district belongs to (``None``: not a district)."""

    geonames_id: int
    name: str
    ascii_name: str
    country: str
    admin1: str | None
    admin1_name: str | None
    admin2_name: str | None
    latitude: float
    longitude: float
    population: int | None
    parent: int | None
    version: str


class AliasRow(NamedTuple):
    """One ``geo_place_aliases`` row the loader decides; the key is built in SQL from ``name``."""

    country: str
    admin1: str
    name: str
    source: AliasSource


class ShapeRow(NamedTuple):
    """One ``geo_country_shapes`` row: a ring of a country's outline (ring 0 the boundary, then its holes)."""

    country_geonames_id: int
    country_code: str
    part: int
    ring: int
    outline: str
    version: str
