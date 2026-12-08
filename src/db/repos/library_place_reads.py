"""The place list of the library: the photos the filter keeps, grouped by the place they were taken in.

One grouped statement per page over ``photo_state s`` joined to its ``photo_places pp`` row (primary
key), under the library filter's conjuncts; the group is a country, a first-level region or a town
(``ix_photo_places_filter`` is ``(project_id, country_code, admin1, geonames_id)``). Most photos
first, ties by key, a keyset cursor on ``(n, key)`` (never ``OFFSET``); ``count(*) OVER ()`` counts the
groups once, before the cursor cuts them. The cover is the photo most recently added to the group that
has a picture to show (``max(photo_key)`` filtered by :data:`COVER_READY`, one aggregate, no sort inside
it; none when the group holds only videos not yet analysed). The first-level names come from ``geo_places``
by ``(country_code, admin1_code)`` for the page's groups only (a hash join over the shared table of
about 237,000 rows: that table has no index on the pair). A ``point`` group (``pp.point_gers_id``) takes its
name from ``geo_points`` by its unique stable id (``uq_geo_points_gers_id``) for the page's groups only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from sqlalchemy import ARRAY, UUID, BigInteger, Text, bindparam, text

from src.db.queries.cover_ready import COVER_READY


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

Level = Literal['country', 'admin1', 'locality', 'point']

_GROUPS: dict[str, tuple[str, str, str]] = {
    # level: (key expression, group columns, test)
    'country': ("'country:' || pp.country_code", 'pp.country_code', 'pp.country_code IS NOT NULL'),
    'admin1': (
        "'admin1:' || pp.country_code || '.' || pp.admin1",
        'pp.country_code, pp.admin1',
        'pp.admin1 IS NOT NULL',
    ),
    'locality': (
        "'locality:' || pp.geonames_id",
        'pp.geonames_id',
        'pp.geonames_id IS NOT NULL',
    ),
    'point': (
        "'point:' || pp.point_gers_id::text",
        'pp.point_gers_id',
        'pp.point_gers_id IS NOT NULL',
    ),
}
_PARENT_TESTS = {
    'country': 'pp.country_code = :place_country',
    'admin1': 'pp.country_code = :place_country AND pp.admin1 = :place_admin1',
}
# the first row (lowest geonames id) of each (country, code) that carries the name, one probe of
# ``ix_geo_places_admin1`` per pair; the country is cast to ``char(2)``, the column's type, so the index is the
# one compared
_ADMIN1_NAMES = text(
    'SELECT t.country AS country_code, t.code AS admin1_code, n.admin1_name '
    'FROM unnest(CAST(:countries AS text[]), CAST(:codes AS text[])) AS t(country, code) '
    'CROSS JOIN LATERAL (SELECT g.admin1_name FROM geo_places g '
    'WHERE g.country_code = CAST(t.country AS char(2)) AND g.admin1_code = t.code '
    'AND g.admin1_name IS NOT NULL ORDER BY g.geonames_id LIMIT 1) n'
).bindparams(bindparam('countries', type_=ARRAY(Text())), bindparam('codes', type_=ARRAY(Text())))


_POINT_NAMES = text('SELECT gers_id, name FROM geo_points WHERE gers_id = ANY(:ids)').bindparams(
    bindparam('ids', type_=ARRAY(UUID(as_uuid=True)))
)


PHOTO_TOWNS_SQL = text(
    'SELECT pp.photo_key, pp.locality FROM photo_places pp '
    'WHERE pp.photo_key = ANY(:keys) AND pp.project_id = :project AND pp.locality IS NOT NULL'
).bindparams(
    bindparam('keys', type_=ARRAY(BigInteger())), bindparam('project', type_=UUID(as_uuid=True))
)
"""Statement P8, the town of each photo of a set: the primary key of ``photo_places`` (``photo_key``). The town's
name is the row's own ``locality``, the same text :func:`places_sql` names a town group by, so nothing is joined."""


@dataclass(frozen=True)
class PlaceGroup:
    key: str
    n: int
    cover_key: int | None
    name: str | None
    groups: int


def places_sql(
    level: Level, where: Sequence[str], *, parent: Literal['country', 'admin1'] | None, after: bool
) -> str:
    """The statement for ``level`` over the photos ``where`` keeps; ``parent`` names the level of the
    place drilled into (``:place_country``, ``:place_admin1``) and ``after`` adds the cursor test
    (``:after_n``, ``:after_key``)."""
    key, columns, test = _GROUPS[level]
    conjuncts = [*where, test]
    if parent is not None:
        conjuncts.append(_PARENT_TESTS[parent])
    name = 'max(pp.locality)' if level == 'locality' else 'NULL::text'
    cut = ' WHERE (g.n < :after_n OR (g.n = :after_n AND g.key > :after_key))' if after else ''
    return (
        f'WITH g AS (SELECT {key} AS key, count(*) AS n, '  # nosec B608  constant fragments; values are bound
        f'max(s.photo_key) FILTER (WHERE {COVER_READY}) AS cover, '
        f'{name} AS name, count(*) OVER () AS groups '
        'FROM photo_state s JOIN photo_places pp ON pp.photo_key = s.photo_key '
        'AND pp.project_id = s.project_id '
        f'WHERE {" AND ".join(conjuncts)} GROUP BY {columns}) '
        f'SELECT g.key, g.n, g.cover, g.name, g.groups FROM g{cut} '
        'ORDER BY g.n DESC, g.key LIMIT :place_limit'
    )


async def place_groups(
    session: AsyncSession,
    level: Level,
    where: Sequence[str],
    params: Mapping[str, Any],
    *,
    parent: Literal['country', 'admin1'] | None,
    after: tuple[int, str] | None,
    limit: int,
    values: Mapping[str, Any],
) -> list[PlaceGroup]:
    """The next ``limit`` groups after the cursor; ``values`` are the parent's bound parts."""
    bound: dict[str, Any] = {**params, **values, 'place_limit': limit}
    if after is not None:
        bound['after_n'], bound['after_key'] = after
    rows = await session.execute(
        text(places_sql(level, where, parent=parent, after=after is not None)), bound
    )
    return [PlaceGroup(r.key, r.n, r.cover, r.name, r.groups) for r in rows]


async def admin1_names(
    session: AsyncSession, pairs: Sequence[tuple[str, str]]
) -> dict[tuple[str, str], str]:
    """The first-level name of each ``(country, admin1 code)`` the data set knows."""
    if not pairs:
        return {}
    rows = await session.execute(
        _ADMIN1_NAMES,
        {'countries': [c for c, _ in pairs], 'codes': [a for _, a in pairs]},
    )
    return {(r.country_code, r.admin1_code): r.admin1_name for r in rows}


async def point_names(session: AsyncSession, ids: Sequence[uuid.UUID]) -> dict[uuid.UUID, str]:
    """The landmark name of each stable id the loaded ``geo_points`` still holds (unique index lookup)."""
    if not ids:
        return {}
    rows = await session.execute(_POINT_NAMES, {'ids': sorted(set(ids))})
    return {r.gers_id: r.name for r in rows}


async def photo_towns(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> dict[int, str]:
    """The town of each photo of ``photo_keys`` that has one, in one statement for the whole set (a
    caption's place; a photo with no town is absent)."""
    if not photo_keys:
        return {}
    rows = await session.execute(
        PHOTO_TOWNS_SQL, {'keys': sorted(set(photo_keys)), 'project': project}
    )
    return {int(r.photo_key): str(r.locality) for r in rows}


__all__ = [
    'PHOTO_TOWNS_SQL',
    'Level',
    'PlaceGroup',
    'admin1_names',
    'photo_towns',
    'place_groups',
    'places_sql',
    'point_names',
]
