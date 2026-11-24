"""The library map: photos with a position, in grid cells, under the library filter.

The workspace map (:mod:`src.services.curation.map_cells`) reads the position a file carried; the
library reads ``photo_state``, the position after its edits and geotags, so an edited photo is on the
map where it now is. The filter is the library's (:func:`src.services.library.query.build`: the
families, the visibility list), the cells, the gate and the policy rules are the workspace map's
(``map_cells.meta_of``, ``collection_of``): under ``drop`` nothing is served, under ``store_coarse``
cells are no finer than about 1 km and the viewport is rounded outward.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.project_context import project_api_base
from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter import filter_conjuncts
from src.db.repos import library_map_reads as reads, library_track_reads as track_reads, photo_reads
from src.db.session import project_tx
from src.domain.library_filter import LibraryFilterSpec
from src.domain.location_policy import DEFAULT_LOCATION_POLICY, snap_box
from src.schemas.curation.map import MapCellCollection
from src.services.curation import map_cells
from src.services.library import query, timeline


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.geo_box import GeoBox
    from src.schemas.curation.map import MapMeta


async def library_map_meta(
    session: AsyncSession, project_id: uuid.UUID, *, tile_url: str, tile_attribution: str
) -> MapMeta:
    """The map page's gate for the library: how many visible photos have a position, the box around
    them and around every visible GPS track (a video's own or a GPX file's), and the tile settings.
    A library of tracked videos and no located photo has a map; unavailable under ``drop``."""
    async with project_tx(session, project_id):
        scope = await query.library_scope(session, project_id)
        policy = scope.location_policy or DEFAULT_LOCATION_POLICY
        binder = Binder()
        where = filter_conjuncts(LibraryFilterSpec(), scope, binder)
        params = binder.params
        located, unlocated, extent = await reads.counts_and_extent(session, where, params)
        n_tracks, track_box = (
            (0, None) if policy == 'drop' else await track_reads.located_tracks(session, project_id)
        )
    return map_cells.meta_of(
        policy,
        located,
        unlocated,
        extent_union(extent, track_box) if policy != 'drop' else None,
        tile_url=tile_url,
        tile_attribution=tile_attribution,
        also_located=n_tracks,
    )


def extent_union(
    a: tuple[float, float, float, float] | None, b: tuple[float, float, float, float] | None
) -> tuple[float, float, float, float] | None:
    """The box around two ``(west, south, east, north)`` boxes, either of which may be absent."""
    if a is None or b is None:
        return a or b
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


async def library_map_cells(
    session: AsyncSession,
    project_id: uuid.UUID,
    f: LibraryFilterSpec,
    *,
    zoom: int,
    box: GeoBox | None,
) -> MapCellCollection:
    """The grid cells of the photos the library filter keeps, at ``zoom``, as the workspace map
    serves them (at most 5,000; ``truncated`` says zoom in).

    Raises:
        FilterNotMovedError: a pending filter field is set (400).
        ValueError: a malformed filter value (400).
    """
    async with project_tx(session, project_id):
        scope = await timeline.scope_for(session, project_id, f)
        policy = scope.location_policy or DEFAULT_LOCATION_POLICY
        precision = min(zoom + map_cells.CELL_ZOOM_OFFSET, map_cells.max_precision(policy))
        built = query.build(scope, query.ListSpec(f))
        if policy == 'drop':
            return MapCellCollection(features=[], precision=precision)
        snapped = None if box is None else snap_box(box, policy)
        cells = await reads.map_grid(
            session,
            project_id,
            built.where,
            built.params,
            zoom=precision,
            box=snapped,
            coarse=policy == 'store_coarse',
            with_pin=precision == map_cells.max_precision(policy),
            cells=map_cells.MAX_CELLS,
        )
        kept = cells[: map_cells.MAX_CELLS]
        pins = await photo_reads.pin_image_ids(
            session, [c.pin for c in kept if c.n == 1 and c.pin is not None]
        )
        located, unlocated, _extent = await reads.counts_and_extent(
            session, built.where, built.params
        )
    return map_cells.collection_of(
        kept,
        precision,
        policy,
        pins,
        project_api_base(),
        truncated=len(cells) > map_cells.MAX_CELLS,
        located=located,
        unlocated=unlocated,
    )
