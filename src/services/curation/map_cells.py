"""The project map: photos with a stored position, aggregated into grid cells on the server.

PostgreSQL holds each photo's position in ``photo_capture`` (``lat``, ``lon``). One ``GROUP BY`` over
the web-mercator tile of the position at the map's zoom gives the cells (15b P15), the centroid
places each cell's marker, and the response is capped (5000 cells), so a 1M-photo project ships a
few thousand features. The viewport box and the position filters use the GiST index X14
(https://www.postgresql.org/docs/18/gist.html).

The policy applies at read time as well as at write time: under ``drop`` nothing is ever served (the
purge may not have run yet), under ``store_coarse`` cells are no finer than about 1 km and the
markers are rounded to 0.01 degree. The item part of the filter is a semi-join on ``item_state``
inside the same statement, so there is no cap on the photos it matches.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final, Literal, cast

from src.config.project_context import project_api_base
from src.db.queries.item_filter import refuse_pending
from src.db.repos import photo_reads
from src.db.repos.item_reads import resolve_scope
from src.db.session import project_tx
from src.domain.geo_box import GeoBox
from src.domain.location_policy import snap_box
from src.schemas.curation.map import (
    MapCellCollection,
    MapCellFeature,
    MapCellGeometry,
    MapCellProperties,
    MapMeta,
)
from src.services.curation.image_facts import picture_thumbnail_url


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter import FilterScope
    from src.db.repos.photo_reads import PictureRef
    from src.domain.item_filter import ItemFilter

MAX_CELLS: Final = 5000
#: Cells per tile at the requested zoom: a map tile is 256 px, a cell 2^3 times finer than a tile.
CELL_ZOOM_OFFSET: Final = 3
MAX_PRECISION: Final = 22
#: A coarse policy keeps about 1 km: tiles at zoom 15 are about 1.2 km wide at the equator.
COARSE_MAX_PRECISION: Final = 15


class MapQueryError(ValueError):
    """The request names a box or tile that does not exist."""


def max_precision(policy: str) -> int:
    return COARSE_MAX_PRECISION if policy == 'store_coarse' else MAX_PRECISION


async def map_meta(
    session: AsyncSession,
    project_id: uuid.UUID,
    policy: str,
    *,
    tile_url: str,
    tile_attribution: str,
) -> MapMeta:
    """The page's gate: nothing is available under `drop`, or without a stored position."""
    async with project_tx(session, project_id):
        totals = await photo_reads.photo_totals(session, project_id)
        extent = (
            await photo_reads.map_extent(session, project_id)
            if totals.located and policy != 'drop'
            else None
        )
    return meta_of(
        policy,
        totals.located,
        totals.unlocated,
        extent,
        tile_url=tile_url,
        tile_attribution=tile_attribution,
    )


def meta_of(
    policy: str,
    located: int,
    unlocated: int,
    extent: tuple[float, float, float, float] | None,
    *,
    tile_url: str,
    tile_attribution: str,
    also_located: int = 0,
) -> MapMeta:
    """The page's gate from the counts and the extent of the positions: nothing is available under
    ``drop`` (every photo counts as without a position) or without one. Shared by the workspace map
    and the library map; ``also_located`` is what the library adds to a photo-less map (its GPS
    tracks, already inside ``extent``) and never changes ``n_located``."""
    if policy == 'drop':
        return MapMeta(
            available=False,
            location_policy='drop',
            n_located=0,
            n_without_location=located + unlocated,
            tile_url=tile_url,
            tile_attribution=tile_attribution,
            max_zoom=0,
        )
    bounds = (
        None
        if extent is None
        else snap_box(
            GeoBox(west=extent[0], south=extent[1], east=extent[2], north=extent[3]), policy
        )
    )
    return MapMeta(
        available=located + also_located > 0,
        location_policy=cast('Literal["drop", "store_coarse", "store"]', policy),
        n_located=located,
        n_without_location=unlocated,
        n_tracks=also_located,
        bounds=bounds,
        tile_url=tile_url,
        tile_attribution=tile_attribution,
        max_zoom=max_precision(policy) - CELL_ZOOM_OFFSET,
    )


def cell_properties(
    cell: photo_reads.MapCell, precision: int, policy: str, pins: dict[int, PictureRef], prefix: str
) -> MapCellProperties:
    last = 2**precision - 1
    tile = f'{precision}/{min(cell.x, last)}/{min(max(cell.y, 0), last)}'
    box = snap_box(tile_box(tile), policy)
    assert box is not None  # `drop` serves no cells at all
    pin = pins.get(cell.pin) if cell.n == 1 and cell.pin is not None else None
    return MapCellProperties(
        count=cell.n,
        tile=tile,
        bounds=box,
        image_id=None if pin is None else pin.image_id,
        thumbnail_url=None if pin is None else picture_thumbnail_url(prefix, pin),
    )


async def _matching_counts(
    session: AsyncSession, project_id: uuid.UUID, f: ItemFilter, scope: FilterScope
) -> tuple[int, int]:
    """``(located, unlocated)`` photos matching ``f``, across the whole map."""
    if f.is_empty():
        totals = await photo_reads.photo_totals(session, project_id)
        return totals.located, totals.unlocated
    located = photo_reads.translate_filter(f, scope, key='c.photo_key', capture='c')
    unlocated = photo_reads.translate_filter(f, scope, key='p.photo_key', capture='c')
    return (
        await photo_reads.count_matching_photos(session, project_id, located, located=True),
        await photo_reads.count_matching_photos(session, project_id, unlocated, located=False),
    )


async def map_cells(
    session: AsyncSession,
    project_id: uuid.UUID,
    policy: str,
    f: ItemFilter,
    *,
    zoom: int,
    box: GeoBox | None,
) -> MapCellCollection:
    """The grid cells of the matching photos at ``zoom`` as a GeoJSON FeatureCollection.

    Raises:
        FilterNotMovedError: the filter sets a field of a family that has not moved.
        ValueError: a malformed filter band or id.
    """
    precision = min(zoom + CELL_ZOOM_OFFSET, max_precision(policy))
    if policy == 'drop':
        return MapCellCollection(features=[], precision=precision)
    refuse_pending(f)
    with_pin = precision == max_precision(policy)  # a pin never reveals a finer position
    prefix = project_api_base()
    async with project_tx(session, project_id):
        scope = await resolve_scope(session, project_id, f)
        flt = photo_reads.translate_filter(f, scope, key='c.photo_key', capture='c')
        cells = await photo_reads.map_grid(
            session,
            project_id,
            zoom=precision,
            flt=flt,
            box=box,
            coarse=policy == 'store_coarse',
            with_pin=with_pin,
            cells=MAX_CELLS,
        )
        kept = cells[:MAX_CELLS]
        pins = await photo_reads.pin_pictures(
            session, [c.pin for c in kept if c.n == 1 and c.pin is not None]
        )
        located, unlocated = await _matching_counts(session, project_id, f, scope)
    return collection_of(
        kept,
        precision,
        policy,
        pins,
        prefix,
        truncated=len(cells) > MAX_CELLS,
        located=located,
        unlocated=unlocated,
    )


def collection_of(
    cells: list[photo_reads.MapCell],
    precision: int,
    policy: str,
    pins: dict[int, PictureRef],
    prefix: str,
    *,
    truncated: bool,
    located: int,
    unlocated: int,
) -> MapCellCollection:
    """The GeoJSON collection of ``cells`` (one Point each at its centroid)."""
    features = [
        MapCellFeature(
            geometry=MapCellGeometry(coordinates=(round(c.lon, 6), round(c.lat, 6))),
            properties=cell_properties(c, precision, policy, pins, prefix),
        )
        for c in cells
    ]
    return MapCellCollection(
        features=features,
        precision=precision,
        truncated=truncated,
        n_located_matching=located,
        n_unlocated_matching=unlocated,
    )


def tile_box(tile: str) -> GeoBox:
    """The degrees box of a `z/x/y` web-mercator tile."""
    try:
        z, x, y = (int(part) for part in tile.split('/'))
    except ValueError as exc:
        msg = 'tile must be z/x/y'
        raise MapQueryError(msg) from exc
    if not (0 <= z <= MAX_PRECISION and 0 <= x < 2**z and 0 <= y < 2**z):
        msg = f'tile {tile!r} does not exist'
        raise MapQueryError(msg)
    n = 2**z

    def lat(row: int) -> float:
        return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * row / n))))

    return GeoBox(
        west=x / n * 360 - 180, east=(x + 1) / n * 360 - 180, north=lat(y), south=lat(y + 1)
    )


__all__ = [
    'CELL_ZOOM_OFFSET',
    'MAX_CELLS',
    'MapQueryError',
    'cell_properties',
    'collection_of',
    'map_cells',
    'map_meta',
    'max_precision',
    'meta_of',
    'tile_box',
]
