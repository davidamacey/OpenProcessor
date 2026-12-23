"""The place job's statements and the loader's: nearest town, country outline, positions,
``photo_places``, ``geo_places``, ``geo_country_shapes``, ``geo_place_aliases``, and PL1, the nearest landmark of ``geo_points``.

The work list is the open ``geocoder`` ledger rows (``ix_analysis_ledger_open``: ``state <> 'done'``
rows only, ordered by ``photo_key`` inside a project). The nearest town is one statement for a whole
batch: a lateral subquery per photo position orders ``geo_places`` by ``point(lon, lat) <-> point(...)``,
which the GiST index ``ix_geo_places_point`` serves as a nearest-neighbour scan
(https://www.postgresql.org/docs/18/gist.html, built-in operator classes: ``point_ops`` orders by
``<->``). The ``<->`` of a ``point`` is planar in degrees, so the eight nearest by it are re-ordered
by the great-circle distance and the first is the answer; the antimeridian is not wrapped.

A position with no town in reach is placed by the country outline it lies in (:data:`COUNTRY_OF`).
``geo_country_shapes`` holds one built-in ``polygon`` per ring (ring 0 the outer boundary of a part,
the rings above it its holes). The statement finds the candidate outer rings through the GiST index on
``box(outline)`` (``box @> box``, ``box_ops``, https://www.postgresql.org/docs/18/gist.html), tests the
position exactly with ``polygon @> point`` (https://www.postgresql.org/docs/18/functions-geometry.html;
a point on the boundary is inside), and drops a ring whose hole of the same part holds the position.
Where outlines overlap the lowest country geonameId answers, so the result never depends on row order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import ARRAY, BigInteger, Float, bindparam, delete, text

from src.db.models.gallery import PhotoPlace
from src.db.repos.upserts import any_of, upsert_distinct
from src.db.rowcount import rows_affected
from src.db.text_fold import folded_sql


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.place_rows import AliasRow, GeoRow, ShapeRow

EARTH_RADIUS_KM = 6371.0088
CANDIDATES = 8
SEED_CHUNK = 50_000
GEO_CHUNK = 5_000
SHAPE_CHUNK = 500
ALIAS_CHUNK = 5_000

_PENDING = text(
    "SELECT photo_key FROM analysis_ledger WHERE project_id = :p AND kind = 'geocoder' "
    "AND state <> 'done' AND photo_key > :after ORDER BY photo_key LIMIT :n"
)
_POSITIONS = text(
    'SELECT photo_key, lat, lon FROM photo_state WHERE photo_key = ANY(:keys) AND lat IS NOT NULL'
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))
_STRIP_TOWNS = text(
    'UPDATE photo_places SET geonames_id = NULL, locality = NULL, point_gers_id = NULL '
    'WHERE photo_key = ANY(:keys) '
    'AND (geonames_id IS NOT NULL OR locality IS NOT NULL OR point_gers_id IS NOT NULL)'
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))
NEAREST = text(
    f"""
    SELECT t.photo_key, coalesce(p.geonames_id, g.geonames_id) AS geonames_id,
           coalesce(p.name, g.name) AS name, coalesce(p.country_code, g.country_code) AS country_code,
           coalesce(p.admin1_code, g.admin1_code) AS admin1_code,
           coalesce(p.admin2_name, g.admin2_name) AS admin2_name, g.km
    FROM unnest(:keys, :lats, :lons) AS t(photo_key, lat, lon)
    LEFT JOIN LATERAL (
      SELECT c.*, {EARTH_RADIUS_KM} * 2 * asin(sqrt(least(1.0,
          power(sin(radians(c.lat - t.lat) / 2), 2)
          + cos(radians(t.lat)) * cos(radians(c.lat)) * power(sin(radians(c.lon - t.lon) / 2), 2)
        ))) AS km
      FROM (
        SELECT g0.geonames_id, g0.name, g0.country_code, g0.admin1_code, g0.admin2_name,
               g0.parent_geonames_id, g0.lat, g0.lon
        FROM geo_places g0
        ORDER BY point(g0.lon, g0.lat) <-> point(t.lon, t.lat)
        LIMIT {CANDIDATES}
      ) c
      ORDER BY km
      LIMIT 1
    ) g ON TRUE
    LEFT JOIN geo_places p ON p.geonames_id = g.parent_geonames_id
    """  # nosec B608  constants only; the positions are bound
).bindparams(
    bindparam('keys', type_=ARRAY(BigInteger())),
    bindparam('lats', type_=ARRAY(Float(53))),
    bindparam('lons', type_=ARRAY(Float(53))),
)
"""The town of each position: the nearest ``geo_places`` row, the eight nearest by the planar order re-ordered
by great-circle distance. When that row is a district (``parent_geonames_id``), the town is its parent, read by
the primary key; ``km`` stays the distance to the district, the row the position is nearest to. A parent that
is absent (a partial load) leaves the district itself."""
NEAREST_POINT = text(
    f"""
    SELECT t.photo_key, g.gers_id, g.name, g.kind, g.metres
    FROM unnest(:keys, :lats, :lons) AS t(photo_key, lat, lon)
    JOIN LATERAL (
      SELECT x.gers_id, x.name, x.kind, x.metres
      FROM (
        SELECT c.gers_id, c.name, c.kind, {EARTH_RADIUS_KM * 1000} * 2 * asin(sqrt(least(1.0,
            power(sin(radians(c.lat - t.lat) / 2), 2)
            + cos(radians(t.lat)) * cos(radians(c.lat)) * power(sin(radians(c.lon - t.lon) / 2), 2)
          ))) AS metres
        FROM (
          SELECT p.gers_id, p.name, p.kind, p.lat, p.lon
          FROM geo_points p
          ORDER BY point(p.lon, p.lat) <-> point(t.lon, t.lat)
          LIMIT {CANDIDATES}
        ) c
      ) x
      WHERE x.metres <= :max_m
      ORDER BY x.metres
      LIMIT 1
    ) g ON TRUE
    """  # nosec B608  constants only; the positions are bound
).bindparams(
    bindparam('keys', type_=ARRAY(BigInteger())),
    bindparam('lats', type_=ARRAY(Float(53))),
    bindparam('lons', type_=ARRAY(Float(53))),
    bindparam('max_m', type_=Float(53)),
)
"""PL1: the nearest landmark of each position within ``:max_m`` metres, one statement per batch. The index
``ix_geo_points_point`` serves ``point(lon, lat) <-> point(...)`` as a nearest-neighbour scan like the towns'
(https://www.postgresql.org/docs/18/gist.html); the eight nearest by that planar order are re-ordered by the
great-circle distance. Positions with no landmark in reach have no row."""
COUNTRY_OF = text(
    """
    SELECT t.photo_key, c.country_code
    FROM unnest(:keys, :lats, :lons) AS t(photo_key, lat, lon)
    JOIN LATERAL (
      SELECT o.country_code
      FROM geo_country_shapes o
      WHERE o.ring = 0
        AND box(o.outline) @> box(point(t.lon, t.lat), point(t.lon, t.lat))
        AND o.outline @> point(t.lon, t.lat)
        AND NOT EXISTS (
          SELECT 1 FROM geo_country_shapes h
          WHERE h.country_geonames_id = o.country_geonames_id AND h.part = o.part
            AND h.ring > 0 AND h.outline @> point(t.lon, t.lat)
        )
      ORDER BY o.country_geonames_id
      LIMIT 1
    ) c ON TRUE
    """
).bindparams(
    bindparam('keys', type_=ARRAY(BigInteger())),
    bindparam('lats', type_=ARRAY(Float(53))),
    bindparam('lons', type_=ARRAY(Float(53))),
)
_DATASET = text('SELECT dataset_version FROM geo_places LIMIT 1')
_SHAPES_OF = text('SELECT 1 FROM geo_country_shapes WHERE dataset_version = :version LIMIT 1')
_DELETE_SHAPES = text('DELETE FROM geo_country_shapes')
_INSERT_SHAPES = text(
    """
    INSERT INTO geo_country_shapes (country_geonames_id, country_code, part, ring, outline,
                                    dataset_version)
    SELECT t.id, t.code, t.part, t.ring, CAST(t.outline AS polygon), t.version
    FROM unnest(CAST(:ids AS integer[]), CAST(:codes AS text[]), CAST(:parts AS integer[]),
                CAST(:rings AS integer[]), CAST(:outlines AS text[]), CAST(:versions AS text[]))
         AS t(id, code, part, ring, outline, version)
    """
)
_DELETE_ALIASES = text('DELETE FROM geo_place_aliases')
_INSERT_ALIASES = text(
    'INSERT INTO geo_place_aliases (key_name, country_code, admin1_code, name, source) '
    f'SELECT k.key, k.country, k.admin1, k.name, k.source FROM (SELECT {folded_sql("t.name")} AS key, '  # nosec B608  constant fragment; values are bound
    't.country, t.admin1, t.name, t.source '
    'FROM unnest(CAST(:countries AS text[]), CAST(:admin1 AS text[]), CAST(:names AS text[]), '
    'CAST(:sources AS text[])) AS t(country, admin1, name, source)) k '
    "WHERE k.key <> '' ON CONFLICT (key_name, country_code, admin1_code) DO NOTHING"
)
# upsert kept as written: INSERT ... SELECT over arrays with a key folded in SQL, not a row mapping
_UPSERT_CURATED = text(
    'INSERT INTO geo_place_aliases (key_name, country_code, admin1_code, name, source) '
    f'SELECT k.key, k.country, k.admin1, k.name, k.source FROM (SELECT {folded_sql("t.name")} AS key, '  # nosec B608  constant fragment; values are bound
    't.country, t.admin1, t.name, t.source '
    'FROM unnest(CAST(:countries AS text[]), CAST(:admin1 AS text[]), CAST(:names AS text[]), '
    'CAST(:sources AS text[])) AS t(country, admin1, name, source)) k '
    "WHERE k.key <> '' ON CONFLICT (key_name, country_code, admin1_code) "
    'DO UPDATE SET name = EXCLUDED.name, source = EXCLUDED.source'
)
_CURATED_LOADED = text(
    "SELECT country_code, admin1_code, name FROM geo_place_aliases WHERE source = 'curated'"
)
_DELETE_CURATED = text("DELETE FROM geo_place_aliases WHERE source = 'curated'")
# upsert kept as written: resets the ledger row only when the analyser changed and the row was done
_SEED = text(
    """
    INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state)
    SELECT s.photo_key, s.project_id, 'geocoder', :analyser, 'pending'
    FROM photo_state s
    WHERE s.lat IS NOT NULL AND s.photo_key > :after AND s.photo_key <= :upto
        -- a position the location policy rounded keeps its place: its country and region came from the exact
        -- point, and naming them again from the rounded one could cross a border. Such a position is on the
        -- coarse grid and its place has no town. A position that only happens to be on the grid has a town, or
        -- (far from every town) is the exact one the file gives
        AND NOT (s.lat = round(s.lat::numeric, 2)::float8 AND s.lon = round(s.lon::numeric, 2)::float8
            AND EXISTS (SELECT 1 FROM photo_places pp WHERE pp.photo_key = s.photo_key
                AND pp.project_id = s.project_id AND pp.geonames_id IS NULL)
            AND NOT EXISTS (SELECT 1 FROM photo_capture pc WHERE pc.photo_key = s.photo_key
                AND pc.location_precision = 'exact' AND pc.lat = s.lat AND pc.lon = s.lon))
    ON CONFLICT (photo_key, kind) DO UPDATE SET analyser_id = :analyser, state = 'pending',
        updated_at = now()
    WHERE analysis_ledger.analyser_id <> :analyser AND analysis_ledger.state = 'done'
    """
)
_MAX_PHOTO_KEY = text('SELECT max(photo_key) FROM photo_state')
# upsert kept as written: already guarded by a tuple IS DISTINCT FROM; INSERT ... SELECT over arrays
_UPSERT_GEO = text(
    """
    INSERT INTO geo_places (geonames_id, name, ascii_name, country_code, admin1_code, admin1_name,
                            admin2_name, lat, lon, population, parent_geonames_id, dataset_version)
    SELECT * FROM unnest(CAST(:ids AS integer[]), CAST(:names AS text[]), CAST(:ascii AS text[]),
                         CAST(:countries AS text[]), CAST(:admin1 AS text[]),
                         CAST(:admin1_names AS text[]), CAST(:admin2_names AS text[]),
                         CAST(:lats AS float8[]), CAST(:lons AS float8[]),
                         CAST(:pops AS integer[]), CAST(:parents AS integer[]),
                         CAST(:versions AS text[]))
    ON CONFLICT (geonames_id) DO UPDATE SET name = excluded.name, ascii_name = excluded.ascii_name,
        country_code = excluded.country_code, admin1_code = excluded.admin1_code,
        admin1_name = excluded.admin1_name, admin2_name = excluded.admin2_name,
        lat = excluded.lat, lon = excluded.lon, population = excluded.population,
        parent_geonames_id = excluded.parent_geonames_id, dataset_version = excluded.dataset_version
    WHERE (geo_places.name, geo_places.ascii_name, geo_places.country_code, geo_places.admin1_code,
           geo_places.admin1_name, geo_places.admin2_name, geo_places.lat, geo_places.lon,
           geo_places.population, geo_places.parent_geonames_id, geo_places.dataset_version)
        IS DISTINCT FROM
          (excluded.name, excluded.ascii_name, excluded.country_code, excluded.admin1_code,
           excluded.admin1_name, excluded.admin2_name, excluded.lat, excluded.lon,
           excluded.population, excluded.parent_geonames_id, excluded.dataset_version)
    """
)
_DELETE_OTHER_VERSIONS = text('DELETE FROM geo_places WHERE dataset_version <> :version')


@dataclass(frozen=True)
class NearestPoint:
    gers_id: uuid.UUID
    name: str
    kind: str
    metres: float


@dataclass(frozen=True)
class NearestPlace:
    geonames_id: int
    name: str
    country_code: str
    admin1_code: str | None
    admin2_name: str | None
    km: float


async def pending_photos(
    session: AsyncSession, project: uuid.UUID, *, after: int, limit: int
) -> list[int]:
    """The next photos after ``after`` whose ``geocoder`` ledger row is open (``ix_analysis_ledger_open``)."""
    rows = await session.execute(_PENDING, {'p': project, 'after': after, 'n': limit})
    return [r.photo_key for r in rows]


async def positions(
    session: AsyncSession, photo_keys: Sequence[int]
) -> dict[int, tuple[float, float]]:
    """``(lat, lon)`` of each photo that has an effective position (``photo_state`` primary key)."""
    if not photo_keys:
        return {}
    rows = await session.execute(_POSITIONS, {'keys': sorted(set(photo_keys))})
    return {r.photo_key: (r.lat, r.lon) for r in rows}


async def nearest_places(
    session: AsyncSession, located: Mapping[int, tuple[float, float]]
) -> dict[int, NearestPlace | None]:
    """The nearest town of each position in one statement; ``None`` when ``geo_places`` is empty."""
    if not located:
        return {}
    keys = sorted(located)
    rows = await session.execute(
        NEAREST,
        {
            'keys': keys,
            'lats': [located[k][0] for k in keys],
            'lons': [located[k][1] for k in keys],
        },
    )
    out: dict[int, NearestPlace | None] = {}
    for r in rows:
        out[r.photo_key] = (
            None
            if r.geonames_id is None
            else NearestPlace(
                r.geonames_id, r.name, r.country_code, r.admin1_code, r.admin2_name, r.km
            )
        )
    return out


async def nearest_points(
    session: AsyncSession, located: Mapping[int, tuple[float, float]], *, max_m: float
) -> dict[int, NearestPoint]:
    """The nearest landmark within ``max_m`` metres of each position (PL1, one statement); a position with
    none is absent."""
    if not located:
        return {}
    keys = sorted(located)
    rows = await session.execute(
        NEAREST_POINT,
        {
            'keys': keys,
            'lats': [located[k][0] for k in keys],
            'lons': [located[k][1] for k in keys],
            'max_m': max_m,
        },
    )
    return {r.photo_key: NearestPoint(r.gers_id, r.name, r.kind, r.metres) for r in rows}


async def countries_at(
    session: AsyncSession, located: Mapping[int, tuple[float, float]]
) -> dict[int, str]:
    """The ISO country whose outline holds each position, in one statement; a position in no outline
    (open sea) is absent."""
    if not located:
        return {}
    keys = sorted(located)
    rows = await session.execute(
        COUNTRY_OF,
        {
            'keys': keys,
            'lats': [located[k][0] for k in keys],
            'lons': [located[k][1] for k in keys],
        },
    )
    return {r.photo_key: r.country_code for r in rows}


async def dataset_version(session: AsyncSession) -> str | None:
    """The version of the loaded data set: the towns of ``geo_places`` together with the country
    outlines of the same version. ``None`` while either is missing, so a place job never marks a photo
    done against half a data set."""
    version: str | None = (await session.execute(_DATASET)).scalar_one_or_none()
    if version is None:
        return None
    has_outlines = (await session.execute(_SHAPES_OF, {'version': version})).first()
    return version if has_outlines is not None else None


async def replace_country_shapes(session: AsyncSession, rows: Sequence[ShapeRow]) -> None:
    """Replace every ring of ``geo_country_shapes`` by ``rows`` (country geonameId, ISO code, part,
    ring, outline text, version), in the caller's transaction: readers see the old set until it
    commits, and a ring the new set no longer has is gone."""
    await session.execute(_DELETE_SHAPES)
    for start in range(0, len(rows), SHAPE_CHUNK):
        ids, codes, parts, rings, outlines, versions = (
            [r[i] for r in rows[start : start + SHAPE_CHUNK]] for i in range(6)
        )
        await session.execute(
            _INSERT_SHAPES,
            {
                'ids': ids, 'codes': codes, 'parts': parts, 'rings': rings,
                'outlines': outlines, 'versions': versions,
            },
        )  # fmt: skip


async def replace_aliases(session: AsyncSession, rows: Sequence[AliasRow]) -> None:
    """Replace every row of ``geo_place_aliases`` by ``rows`` (country code, admin1 code, name, source), in the
    caller's transaction (readers see the old set until it commits). The key of a name is built in SQL
    (:func:`src.db.text_fold.folded_sql`, the parser's own fold); a name that folds to nothing is left out and
    the first of two spellings that fold alike is kept (the key is the region's name by the parser's rule)."""
    await session.execute(_DELETE_ALIASES)
    for start in range(0, len(rows), ALIAS_CHUNK):
        countries, codes, names, sources = (
            [r[i] for r in rows[start : start + ALIAS_CHUNK]] for i in range(4)
        )
        await session.execute(
            _INSERT_ALIASES,
            {'countries': countries, 'admin1': codes, 'names': names, 'sources': sources},
        )


async def curated_aliases_loaded(session: AsyncSession) -> set[tuple[str, str, str]]:
    """The ``(country, admin1 code, name)`` of every curated alias now loaded."""
    result = await session.execute(_CURATED_LOADED)
    return {(c, a, n) for c, a, n in result.all()}


async def replace_curated_aliases(session: AsyncSession, rows: Sequence[AliasRow]) -> None:
    """Replace the curated rows of ``geo_place_aliases`` by ``rows`` in the caller's transaction, leaving the
    GeoNames rows alone; a curated name that folds like a GeoNames one takes its row, as in a full load."""
    await session.execute(_DELETE_CURATED)
    if rows:
        countries, codes, names, sources = ([r[i] for r in rows] for i in range(4))
        await session.execute(
            _UPSERT_CURATED,
            {'countries': countries, 'admin1': codes, 'names': names, 'sources': sources},
        )


async def write_places(
    session: AsyncSession, project: uuid.UUID, rows: Sequence[Mapping[str, Any]]
) -> int:
    """Upsert ``photo_places`` rows (each with ``photo_key`` and ``analyser_id``); the rows changed."""
    return await upsert_distinct(
        session, PhotoPlace, [{'project_id': project, **r} for r in rows], key=('photo_key',)
    )


async def clear_places(session: AsyncSession, photo_keys: Sequence[int]) -> int:
    """Delete the places of the photos (no position left, or a policy that keeps none)."""
    if not photo_keys:
        return 0
    result = await session.execute(
        delete(PhotoPlace).where(any_of(PhotoPlace.photo_key, photo_keys))
    )
    return rows_affected(result)


async def strip_towns(session: AsyncSession, photo_keys: Sequence[int]) -> int:
    """Take the town and the landmark out of the photos' places (a policy that keeps country and region only),
    by the ``photo_places`` primary key; the rows changed."""
    if not photo_keys:
        return 0
    result = await session.execute(_STRIP_TOWNS, {'keys': sorted(set(photo_keys))})
    return rows_affected(result)


async def seed_pending(session: AsyncSession, analyser_id: int, *, after: int, upto: int) -> int:
    """Open a ``geocoder`` ledger row for every located photo in ``(after, upto]`` that has none or
    whose row is ``done`` for another analyser (a new data set); the rows written."""
    result = await session.execute(_SEED, {'analyser': analyser_id, 'after': after, 'upto': upto})
    return rows_affected(result)


async def max_photo_key(session: AsyncSession) -> int:
    """The highest ``photo_state`` key of the deployment (0 when there is none): the end of a seed."""
    return int((await session.execute(_MAX_PHOTO_KEY)).scalar_one_or_none() or 0)


async def upsert_geo_places(session: AsyncSession, rows: Sequence[GeoRow]) -> None:
    """Upsert one chunk of ``geo_places`` rows given as tuples in column order (id, name, ascii,
    country, admin1 code, admin1 name, admin2 name, lat, lon, population, parent, version). A row
    that equals the stored one is left untouched (no new tuple, no WAL): a reload of the same data set
    writes nothing."""
    ids, names, ascii_names, countries, a1, a1n, a2n, lats, lons, pops, parents, versions = (
        [r[i] for r in rows] for i in range(12)
    )
    await session.execute(
        _UPSERT_GEO,
        {
            'ids': ids, 'names': names, 'ascii': ascii_names, 'countries': countries,
            'admin1': a1, 'admin1_names': a1n, 'admin2_names': a2n, 'lats': lats, 'lons': lons,
            'pops': pops, 'parents': parents, 'versions': versions,
        },
    )  # fmt: skip


async def delete_other_versions(session: AsyncSession, version: str) -> int:
    result = await session.execute(_DELETE_OTHER_VERSIONS, {'version': version})
    return rows_affected(result)
