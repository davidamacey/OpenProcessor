"""The one visibility rule for a photo's coordinates: the project's ``location_policy``.

Every writer and every reader of a location goes through :func:`apply_location_policy`; a path that
did not would be the location leak the research spatial plan 3.1 cites (one mapper for every read
path). ``store`` keeps the fix as parsed, ``store_coarse`` keeps latitude and longitude rounded to
0.01 degree (about 1 km) and nothing finer, ``drop`` keeps no coordinate at all. An unknown policy
fails closed.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, Final

from src.domain.capture_metadata import CaptureLocation, CaptureMetadata
from src.domain.geo_box import GeoBox


LOCATION_POLICIES: Final = ('drop', 'store_coarse', 'store')
DEFAULT_LOCATION_POLICY: Final = 'store'
COARSE_DECIMALS: Final = 2


def coarse_location(location: CaptureLocation) -> CaptureLocation | None:
    """``location`` rounded to :data:`COARSE_DECIMALS` decimals with altitude, accuracy and
    heading removed; ``None`` when rounding lands on (0, 0), which is no location."""
    lat = round(location.latitude, COARSE_DECIMALS)
    lon = round(location.longitude, COARSE_DECIMALS)
    if lat == 0 and lon == 0:
        return None
    return CaptureLocation(latitude=lat, longitude=lon, precision='coarse')


def apply_location_policy(meta: CaptureMetadata, policy: str) -> CaptureMetadata:
    """``meta`` as the project's ``policy`` lets it be stored or served."""
    _check_policy(policy)
    if meta.location is None or policy == 'store':
        return meta
    if policy == 'drop':
        return replace(meta, location=None)
    return replace(meta, location=coarse_location(meta.location))


_ROW_POSITION: Final = (
    'lat', 'lon', 'altitude_m', 'location_accuracy_m', 'heading_deg', 'location_precision',
    'gps_speed_mps', 'gps_direction_ref', 'gps_datum',
)  # fmt: skip


def capture_row_within(row: Mapping[str, Any], policy: str) -> dict[str, Any]:
    """``row`` (``photo_capture`` columns; a write may name only some) with its position as
    ``policy`` allows. A column the row does not name is not written, so none is added."""
    if row.get('lat') is None:
        return dict(row)
    stored = CaptureLocation(
        latitude=row['lat'],
        longitude=row['lon'],
        altitude_m=row.get('altitude_m'),
        accuracy_m=row.get('location_accuracy_m'),
        heading_deg=row.get('heading_deg'),
        precision=row.get('location_precision', 'exact'),
        speed_mps=row.get('gps_speed_mps'),
        direction_ref=row.get('gps_direction_ref'),
        datum=row.get('gps_datum'),
    )
    meta = CaptureMetadata(exif_status=row['exif_status'], location=stored)
    place = apply_location_policy(meta, policy).location
    kept = (
        dict.fromkeys(_ROW_POSITION)
        if place is None
        else {
            'lat': place.latitude,
            'lon': place.longitude,
            'altitude_m': place.altitude_m,
            'location_accuracy_m': place.accuracy_m,
            'heading_deg': place.heading_deg,
            'location_precision': place.precision,
            'gps_speed_mps': place.speed_mps,
            'gps_direction_ref': place.direction_ref,
            'gps_datum': place.datum,
        }
    )
    return {**row, **{c: v for c, v in kept.items() if c in row}}


def serves_places(policy: str | None) -> bool:
    """Whether any name of where a photo was taken (a country, a region) may be stored or served: every
    policy but ``drop``. No policy, or one this build does not know, names nothing."""
    return policy in ('store', 'store_coarse')


def serves_towns(policy: str | None) -> bool:
    """Whether a town or a landmark may be stored or served. They are finer than the rounded position, so
    under ``store`` only."""
    return policy == 'store'


# a phone holds a facts revision in 32 bits: the memory's revision below, how coarse the policy was above
_FACTS_COARSENESS_BIT: Final = 30


def _coarseness(policy: str) -> int:
    return len(LOCATION_POLICIES) - 1 - LOCATION_POLICIES.index(policy)


def facts_token(revision: int, policy: str) -> int:
    """The ``facts_revision`` a phone is given with the facts of a memory: the memory's ``revision`` and how
    coarse the location policy was that the facts were read under (``revision`` alone under ``store``)."""
    return (_coarseness(policy) << _FACTS_COARSENESS_BIT) | revision


def facts_token_revision(token: int, policy: str) -> int | None:
    """The revision a :func:`facts_token` holds; ``None`` for facts read under a finer policy than ``policy``,
    which a draft may no longer be written from."""
    coarseness, revision = divmod(token, 1 << _FACTS_COARSENESS_BIT)
    return revision if coarseness >= _coarseness(policy) else None


def position_within(
    lat: float | None, lon: float | None, policy: str | None
) -> tuple[float, float] | None:
    """``(lat, lon)`` as ``policy`` lets it be stored or served; ``None`` for no position, one the policy
    keeps none of (no policy and an unknown one included) or one that rounds to (0, 0)."""
    if lat is None or lon is None or not serves_places(policy):
        return None
    if policy == 'store':
        return lat, lon
    kept = coarse_location(CaptureLocation(latitude=lat, longitude=lon))
    return None if kept is None else (kept.latitude, kept.longitude)


def purge_due(policy: str, purged: str | None) -> bool:
    """Whether what a project stores may be finer than ``policy``: a tightened policy with no purge
    recorded for it (``purged`` is the machine setting ``location_purged_policy``)."""
    return policy not in ('store', purged)


def _check_policy(policy: str) -> None:
    if policy not in LOCATION_POLICIES:
        msg = f'location_policy must be one of {LOCATION_POLICIES}, not {policy!r}'
        raise ValueError(msg)


def _outward(value: float, *, up: bool) -> float:
    scaled = round(value * 10**COARSE_DECIMALS, 6)
    return (math.ceil(scaled) if up else math.floor(scaled)) / 10**COARSE_DECIMALS


def snap_box(box: GeoBox, policy: str) -> GeoBox | None:
    """``box`` as an area filter may ask it under ``policy``: coarse rounds every edge outward
    to :data:`COARSE_DECIMALS`, so a drawn area never reveals a position finer than the policy
    serves; ``None`` under ``drop`` (nothing matches)."""
    _check_policy(policy)
    if policy == 'drop':
        return None
    if policy == 'store':
        return box
    return GeoBox(
        west=max(-180.0, _outward(box.west, up=False)),
        south=max(-90.0, _outward(box.south, up=False)),
        east=min(180.0, _outward(box.east, up=True)),
        north=min(90.0, _outward(box.north, up=True)),
    )


def snap_polygon(
    vertices: list[tuple[float, float]], policy: str
) -> list[tuple[float, float]] | None:
    """``vertices`` (lon, lat) rounded to :data:`COARSE_DECIMALS` under ``store_coarse``;
    ``None`` under ``drop``."""
    _check_policy(policy)
    if policy == 'drop':
        return None
    if policy == 'store':
        return vertices
    return [(round(lon, COARSE_DECIMALS), round(lat, COARSE_DECIMALS)) for lon, lat in vertices]


__all__ = [
    'COARSE_DECIMALS',
    'DEFAULT_LOCATION_POLICY',
    'LOCATION_POLICIES',
    'apply_location_policy',
    'coarse_location',
    'facts_token',
    'facts_token_revision',
    'position_within',
    'purge_due',
    'serves_places',
    'serves_towns',
    'snap_box',
    'snap_polygon',
]
