"""Statements of the library's events and trips and of the places their settings name.

Every function takes a session already inside ``project_tx`` and never commits.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import ARRAY, Integer, bindparam, text


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

# the names of towns by their GeoNames id (the primary key of ``geo_places``)
_LOCALITY_NAMES = text(
    'SELECT geonames_id, name FROM geo_places WHERE geonames_id = ANY(:ids)'
).bindparams(bindparam('ids', type_=ARRAY(Integer())))


async def locality_names(session: AsyncSession, geonames_ids: Sequence[int]) -> dict[int, str]:
    """The name of each town of the data set among ``geonames_ids``; an id the data set lacks is
    absent."""
    wanted = sorted(set(geonames_ids))
    if not wanted:
        return {}
    rows = await session.execute(_LOCALITY_NAMES, {'ids': wanted})
    return {r.geonames_id: r.name for r in rows}
