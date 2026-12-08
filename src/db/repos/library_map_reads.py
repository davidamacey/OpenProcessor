"""The reads of the library map: grid cells, counts and extent over ``photo_state``.

The workspace map reads the position a file carried (``photo_capture``); the library's position is the
one after its edits and geotags, ``photo_state.lat`` and ``lon``, so these statements read that. The
conjuncts are the library filter's (:func:`src.services.library.query.build`), the viewport box and the
located test use the GiST expression index ``ix_photo_state_location`` (``point(lon, lat)`` where
``lat IS NOT NULL``; https://www.postgresql.org/docs/18/gist.html). The cell statement is the
workspace one (:func:`src.db.repos.photo_reads.map_grid_statement`) over another source.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import text

from src.db.queries.item_filter.photos import in_box
from src.db.queries.item_filter.scope import Binder
from src.db.repos.photo_reads import MapCell, map_grid_statement


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence
    from typing import Any

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.geo_box import GeoBox


def cells_sql(where: Sequence[str], *, coarse: bool, with_pin: bool) -> str:
    """The grid cells of the located photos ``where`` keeps (conjuncts over ``photo_state s``)."""
    return map_grid_statement(
        box_sql='TRUE',
        where=where,
        coarse=coarse,
        with_pin=with_pin,
        source='photo_state',
        alias='s',
    )


async def map_grid(
    session: AsyncSession,
    project_id: uuid.UUID,
    where: Sequence[str],
    params: Mapping[str, Any],
    *,
    zoom: int,
    box: GeoBox | None,
    coarse: bool,
    with_pin: bool,
    cells: int,
) -> list[MapCell]:
    """At most ``cells + 1`` cells at ``zoom`` (the extra one says there were more); ``box`` is the
    viewport, already snapped to the policy."""
    conjuncts = list(where)
    values = dict(params)
    if box is not None:
        binder = Binder(prefix='mbx')
        conjuncts.append(in_box(box, binder, 's', 'photo_state'))
        values.update(binder.params)
    result = await session.execute(
        text(cells_sql(conjuncts, coarse=coarse, with_pin=with_pin)),
        {**values, 'project': project_id, 'z': zoom, 'cells': cells + 1},
    )
    return [MapCell(r.x, r.y, r.n, r.clat, r.clon, r.pin) for r in result]


def counts_sql(where: Sequence[str]) -> str:
    """``(located, without a position)`` of the photos ``where`` keeps, and the box around the
    positions: one pass."""
    return (
        'SELECT count(*) FILTER (WHERE s.lat IS NOT NULL) AS located, '  # nosec B608  constant fragments; values are bound
        'count(*) FILTER (WHERE s.lat IS NULL) AS unlocated, '
        'min(s.lon) AS w, min(s.lat) AS so, max(s.lon) AS e, max(s.lat) AS n '
        f'FROM photo_state s WHERE {" AND ".join(where)}'
    )


async def counts_and_extent(
    session: AsyncSession, where: Sequence[str], params: Mapping[str, Any]
) -> tuple[int, int, tuple[float, float, float, float] | None]:
    """``(located, unlocated, (west, south, east, north) or None)`` over the photos ``where`` keeps."""
    row = (await session.execute(text(counts_sql(where)), dict(params))).one()
    extent = None if row.w is None else (row.w, row.so, row.e, row.n)
    return int(row.located), int(row.unlocated), extent
