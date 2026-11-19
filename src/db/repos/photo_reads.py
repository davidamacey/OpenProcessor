"""The photo reads: a page of photos with their card facts, one photo's page, the analysers' names
and the map grid (15b P6 and P15, rows 24 to 30).

The session is already inside ``project_tx``; nothing is written. A page is one statement: the
limited subquery holds the sort, the filter and the item semi-join, so the page is never cut short
after the ``LIMIT``; the outer part joins the card facts of the page's photos only. The counts come
from ``photo_counts_now`` (base rows and pending deltas: exact), the sort and the label-state
filter from the base ``photo_counts`` (index X24, lagging by at most one compaction).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import text

from src.db.queries.item_filter import item_filter_sql, set_fields, visibility_clauses
from src.db.queries.item_filter.photos import PhotoBinder, in_box, photo_clauses, split_photo_fields
from src.domain.wire_ids import to_wire


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter import FilterScope
    from src.domain.geo_box import GeoBox
    from src.domain.item_filter import ItemFilter

CARD_ITEMS_MAX: Final = 50
"""Items drawn on one card; the card says when there were more."""
DETAIL_ITEMS_MAX: Final = 500


@dataclass(frozen=True)
class PageSegment:
    """One segment of a sort, as the service built it from the sort's keys.

    ``kind`` is the statement's shape: ``photos`` (``photos p``), ``taken`` (the capture time: the
    present rows drive from ``photo_capture`` and use index X13, the missing rows from ``photos``)
    or ``counts`` (``photo_counts pc``, index X24). ``select_list`` is the sort's columns ``k0..``,
    ``keyset_sql`` and ``keyset_params`` the rows after the cursor, ``order_sql`` the inner order and
    ``outer_order_sql`` the same order over the subquery's ``pg.k0..``."""

    kind: str
    seg: str
    select_list: str
    key_labels: str
    keyset_sql: str
    keyset_params: Mapping[str, Any]
    order_sql: str
    outer_order_sql: str


@dataclass(frozen=True)
class PageFilter:
    """What a page asks beyond its sort, already translated.

    ``photo`` are conjuncts over the photo ``p`` (and its capture ``c``), ``counts`` over the base
    ``photo_counts`` row ``pc``, ``items`` the item filter over ``item_state s`` (empty: no item
    semi-join). ``params`` binds them all."""

    photo: Sequence[str] = ()
    counts: Sequence[str] = ()
    items: str = ''
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PhotoFilterSql:
    """The item filter split for a statement over photos: ``photo`` conjuncts over the photo, ``items``
    the item part over ``item_state s`` (empty when the filter asks nothing of items) and ``params``
    for both (``pho<n>`` and ``flt<n>`` never collide)."""

    photo: list[str]
    items: str
    params: dict[str, Any]


def translate_filter(
    f: ItemFilter,
    scope: FilterScope,
    *,
    key: str,
    photo: str | None = None,
    capture: str | None = None,
    include_test: bool = False,
) -> PhotoFilterSql:
    """``f`` as SQL over a photo list or the map: the photo fields asked of the photos
    (``key`` the photo key expression, ``photo`` and ``capture`` the caller's aliases), the rest of
    the items under the browse visibility. The location policy is ``scope``'s (from
    :func:`~src.db.repos.item_reads.resolve_scope`).

    Raises:
        FilterNotMovedError: a field of a family that has not moved is set (call
            :func:`~src.db.queries.item_filter.refuse_pending` before the transaction opens).
        ValueError: a malformed band or id.
    """
    photo_part, item_part = split_photo_fields(f)
    binder = PhotoBinder()
    conjuncts = photo_clauses(
        photo_part,
        binder,
        key=key,
        photo=photo,
        capture=capture,
        policy=scope.location_policy or 'store',
    )
    if not set_fields(item_part):
        return PhotoFilterSql(conjuncts, '', binder.params)
    extra = visibility_clauses(
        include_test=include_test, include_excluded='excluded' in f.review_status
    )
    sql = item_filter_sql(item_part, scope, extra=extra)
    return PhotoFilterSql(conjuncts, sql.where, {**binder.params, **sql.params})


def _from(kind: str, seg: str, *, counts: bool) -> str:
    join_counts = ' JOIN photo_counts pc ON pc.photo_key = p.photo_key' if counts else ''
    if kind == 'taken' and seg == 'v':
        return f'FROM photo_capture c JOIN photos p ON p.photo_key = c.photo_key{join_counts}'
    if kind == 'taken':
        return f'FROM photos p LEFT JOIN photo_capture c ON c.photo_key = p.photo_key{join_counts}'
    if kind == 'counts':
        return 'FROM photo_counts pc JOIN photos p ON p.photo_key = pc.photo_key'
    return f'FROM photos p{join_counts}'


def _naive(sql: str, kind: str) -> str:
    """The capture time is a plain timestamp: the cursor carries it with a zone, the comparison
    does not, or the planner could not use index X13."""
    return sql.replace('AS timestamptz)', 'AS timestamp)') if kind == 'taken' else sql


def page_statement(
    segment: PageSegment,
    flt: PageFilter,
    *,
    project_id: uuid.UUID,
    limit: int,
    include_test: bool,
) -> tuple[str, dict[str, Any]]:
    """P6: the statement of one segment of a page and its bound values (``limit`` rows, the
    caller asks for one more than it serves)."""
    kind, seg = segment.kind, segment.seg
    needs_counts = bool(flt.counts) or kind == 'counts'
    conds = ['p.project_id = :project', *flt.photo, *flt.counts, segment.keyset_sql]
    if kind == 'taken' and seg == 'v':
        conds.append('c.project_id = :project')
    if kind == 'counts':
        conds.append('pc.project_id = :project')
    if flt.items:
        conds.append(
            'EXISTS (SELECT 1 FROM item_state s WHERE s.photo_key = p.photo_key '  # nosec B608
            f'AND s.project_id = :project AND {flt.items})'
        )
    inner = (
        f'SELECT p.photo_key, {segment.select_list} {_from(kind, seg, counts=needs_counts)} '
        f'WHERE {" AND ".join(c for c in conds if c)} ORDER BY {segment.order_sql} LIMIT :lim'
    )
    sql = f"""
SELECT {segment.key_labels}, p.photo_key, p.image_id, p.source, p.source_identifier, p.storage_key,
       p.width, p.height, p.created_at, c.taken_local, c.taken_utc, (c.lat IS NOT NULL) AS located,
       k.items, k.labeled, k.validated, k.unlabeled, k.in_holdout, b.item_keys
FROM ({inner}) pg
JOIN photos p ON p.photo_key = pg.photo_key
LEFT JOIN photo_capture c ON c.photo_key = p.photo_key
LEFT JOIN LATERAL (
  SELECT coalesce(sum(n.n), 0)::int AS items, coalesce(sum(n.labeled), 0)::int AS labeled,
         coalesce(sum(n.validated), 0)::int AS validated,
         coalesce(sum(n.unlabeled), 0)::int AS unlabeled,
         coalesce(sum(n.in_holdout), 0)::int AS in_holdout
  FROM photo_counts_now n WHERE n.photo_key = p.photo_key) k ON true
CROSS JOIN LATERAL (
  SELECT coalesce(array_agg(t.item_key ORDER BY t.rank, t.crop_id), '{{}}') AS item_keys
  FROM (SELECT s.item_key, s.rank, s.crop_id FROM item_state s
        WHERE s.photo_key = p.photo_key AND NOT s.excluded AND (:include_test OR NOT s.holdout)
        ORDER BY s.rank, s.crop_id LIMIT :box_limit) t) b
ORDER BY {segment.outer_order_sql}
"""  # nosec B608  constants and bound names only
    params: dict[str, Any] = {
        **flt.params,
        **segment.keyset_params,
        'project': project_id,
        'lim': limit,
        'include_test': include_test,
        'box_limit': CARD_ITEMS_MAX,
    }
    return _naive(sql, kind), params


@dataclass(frozen=True)
class PhotoRow:
    """One photo of a page with the facts its card serves."""

    photo_key: int
    image_id: str
    source: str
    source_identifier: str | None
    storage_key: str
    width: int
    height: int
    created_at: dt.datetime
    taken_local: dt.datetime | None
    taken_utc: dt.datetime | None
    located: bool
    items: int
    labeled: int
    validated: int
    unlabeled: int
    in_holdout: int
    item_keys: list[int]


def photo_row(row: Mapping[str, Any]) -> PhotoRow:
    names = PhotoRow.__dataclass_fields__
    values = {n: row[n] for n in names}
    values['image_id'] = to_wire(row['image_id'])
    values['item_keys'] = list(row['item_keys'])
    return PhotoRow(**values)


async def page_rows(
    session: AsyncSession,
    segment: PageSegment,
    flt: PageFilter,
    *,
    project_id: uuid.UUID,
    limit: int,
    include_test: bool,
) -> list[dict[str, Any]]:
    """The rows of one segment (up to ``limit``): the sort columns ``k0..`` and the card facts."""
    sql, params = page_statement(
        segment, flt, project_id=project_id, limit=limit, include_test=include_test
    )
    result = await session.execute(text(sql), params)
    return [dict(r) for r in result.mappings()]


@dataclass(frozen=True)
class PhotoDetail:
    """One photo with what its page serves besides its items."""

    photo_key: int
    image_id: str
    source: str
    source_identifier: str | None
    storage_key: str
    width: int
    height: int
    created_at: dt.datetime
    taken_local: dt.datetime | None
    taken_utc: dt.datetime | None
    lat: float | None
    lon: float | None
    location_precision: str | None
    dataset_split: str | None
    items: int
    labeled: int
    validated: int
    unlabeled: int
    in_holdout: int
    item_keys: list[int]
    items_total: int


_DETAIL_SQL = text(
    """
SELECT p.photo_key, p.image_id, p.source, p.source_identifier, p.storage_key, p.width, p.height,
       p.created_at, c.taken_local, c.taken_utc, c.lat, c.lon, c.location_precision,
       (SELECT pv.dataset_split FROM photo_provenance pv
        WHERE pv.photo_key = p.photo_key AND pv.dataset_split IS NOT NULL
        ORDER BY pv.provenance_key LIMIT 1) AS dataset_split,
       k.items, k.labeled, k.validated, k.unlabeled, k.in_holdout, k.total, b.item_keys
FROM photos p
LEFT JOIN photo_capture c ON c.photo_key = p.photo_key
CROSS JOIN LATERAL (
  SELECT count(*) FILTER (WHERE NOT s.excluded)::int AS items,
         count(*) FILTER (WHERE NOT s.excluded AND s.class_id IS NOT NULL)::int AS labeled,
         count(*) FILTER (WHERE NOT s.excluded AND s.class_validated)::int AS validated,
         count(*) FILTER (WHERE NOT s.excluded AND s.class_id IS NULL)::int AS unlabeled,
         count(*) FILTER (WHERE NOT s.excluded AND s.holdout)::int AS in_holdout,
         count(*)::int AS total
  FROM item_state s WHERE s.photo_key = p.photo_key) k
CROSS JOIN LATERAL (
  SELECT coalesce(array_agg(t.item_key ORDER BY t.rank, t.crop_id), '{}') AS item_keys
  FROM (SELECT s.item_key, s.rank, s.crop_id FROM item_state s WHERE s.photo_key = p.photo_key
        ORDER BY s.rank, s.crop_id LIMIT :max_items) t) b
WHERE p.project_id = :project AND p.image_id = :image_id
"""
)


async def photo_detail(
    session: AsyncSession, project_id: uuid.UUID, image_id: uuid.UUID
) -> PhotoDetail | None:
    """P6 for one photo: its facts, its counts (held-out items included, set-aside ones never)
    and the keys of its items by rank, at most :data:`DETAIL_ITEMS_MAX`. ``None`` for no such
    photo."""
    result = await session.execute(
        _DETAIL_SQL, {'project': project_id, 'image_id': image_id, 'max_items': DETAIL_ITEMS_MAX}
    )
    row = result.mappings().first()
    if row is None:
        return None
    values = {n: row[n] for n in PhotoDetail.__dataclass_fields__ if n not in ('items_total',)}
    values['image_id'] = to_wire(row['image_id'])
    values['item_keys'] = list(row['item_keys'])
    return PhotoDetail(**values, items_total=row['total'])


async def analyser_names(
    session: AsyncSession, analyser_ids: Sequence[int]
) -> dict[int, tuple[str, str]]:
    """``analyser_id -> (name, version)`` of the ids, one statement (``pk_analysers``)."""
    if not analyser_ids:
        return {}
    result = await session.execute(
        text('SELECT analyser_id, name, version FROM analysers WHERE analyser_id = ANY(:ids)'),
        {'ids': sorted(set(analyser_ids))},
    )
    return {r.analyser_id: (r.name, r.version) for r in result}


def map_grid_statement(*, box_sql: str, where: Sequence[str], coarse: bool, with_pin: bool) -> str:
    """P15: the cells of the zoom ``:z`` over the located photos matching ``where`` (conjuncts over
    ``c``), inside ``box_sql`` (a condition over ``c``), at most ``:cells + 1`` of them. A coarse
    policy rounds the centroids in the statement. ``with_pin`` adds the photo of a cell
    (``pin``, meaningful when the cell holds one: the finest zoom)."""
    lat, lon = 'avg(c.lat)', 'avg(c.lon)'
    if coarse:
        lat, lon = f'round({lat}::numeric, 2)::float8', f'round({lon}::numeric, 2)::float8'
    pin = 'min(c.photo_key)' if with_pin else 'NULL::bigint'
    conds = ['c.project_id = :project', 'c.lat IS NOT NULL', box_sql, *where]
    cell = 'floor((c.lon + 180) / 360 * pow(2, :z))::int AS x, '
    cell += 'floor((1 - ln(tan(radians(c.lat)) + 1 / cos(radians(c.lat))) / pi()) / 2 '
    cell += '* pow(2, :z))::int AS y'
    where = ' AND '.join(conds)
    select = f'SELECT {cell}, count(*) AS n, {lat} AS clat, {lon} AS clon, {pin} AS pin '
    return select + f'FROM photo_capture c WHERE {where} GROUP BY 1, 2 LIMIT :cells'  # nosec B608


@dataclass(frozen=True)
class MapCell:
    x: int
    y: int
    n: int
    lat: float
    lon: float
    pin: int | None


def _located_where(flt: PhotoFilterSql, box: GeoBox | None) -> tuple[list[str], dict[str, Any]]:
    """The conjuncts of a statement over ``photo_capture c``: the photo part, the item semi-join
    and the viewport ``box`` (already snapped to the policy)."""
    where = list(flt.photo)
    params = dict(flt.params)
    if flt.items:
        where.append(
            'EXISTS (SELECT 1 FROM item_state s WHERE s.photo_key = c.photo_key '  # nosec B608
            f'AND s.project_id = :project AND {flt.items})'
        )
    if box is not None:
        binder = PhotoBinder(params={k: v for k, v in params.items() if k.startswith('pho')})
        where.append(in_box(box, binder, 'c'))
        params.update(binder.params)
    return where, params


def _unlocated_where(flt: PhotoFilterSql) -> tuple[list[str], dict[str, Any]]:
    where = list(flt.photo)
    if flt.items:
        where.append(
            'EXISTS (SELECT 1 FROM item_state s WHERE s.photo_key = p.photo_key '  # nosec B608
            f'AND s.project_id = :project AND {flt.items})'
        )
    return where, dict(flt.params)


async def map_grid(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    zoom: int,
    flt: PhotoFilterSql,
    box: GeoBox | None,
    coarse: bool,
    with_pin: bool,
    cells: int,
) -> list[MapCell]:
    """P15 executed: at most ``cells + 1`` grid cells (the extra one says there were more).
    ``flt`` is built with ``key='c.photo_key', capture='c'``."""
    where, params = _located_where(flt, box)
    sql = map_grid_statement(box_sql='TRUE', where=where, coarse=coarse, with_pin=with_pin)
    result = await session.execute(
        text(sql), {**params, 'project': project_id, 'z': zoom, 'cells': cells + 1}
    )
    return [MapCell(r.x, r.y, r.n, r.clat, r.clon, r.pin) for r in result]


async def pin_image_ids(session: AsyncSession, photo_keys: Sequence[int]) -> dict[int, str]:
    """The wire ids of the photos ``photo_keys`` (one statement, the primary key)."""
    if not photo_keys:
        return {}
    result = await session.execute(
        text('SELECT photo_key, image_id FROM photos WHERE photo_key = ANY(:keys)'),
        {'keys': sorted(set(photo_keys))},
    )
    return {r.photo_key: to_wire(r.image_id) for r in result}


@dataclass(frozen=True)
class PhotoTotals:
    """Photos with and without a stored position, from the summary (``sum_photos_now``)."""

    located: int
    unlocated: int


async def photo_totals(session: AsyncSession, project_id: uuid.UUID) -> PhotoTotals:
    """P3: the exact photo totals of the project, base rows plus pending deltas."""
    result = await session.execute(
        text(
            'SELECT coalesce(sum(n) FILTER (WHERE located), 0)::bigint AS located, '
            'coalesce(sum(n) FILTER (WHERE NOT located), 0)::bigint AS unlocated '
            'FROM sum_photos_now WHERE project_id = :project'
        ),
        {'project': project_id},
    )
    row = result.one()
    return PhotoTotals(int(row.located), int(row.unlocated))


async def map_extent(
    session: AsyncSession, project_id: uuid.UUID
) -> tuple[float, float, float, float] | None:
    """``(west, south, east, north)`` around every stored position; ``None`` when there is none."""
    result = await session.execute(
        text(
            'SELECT min(lon) AS w, min(lat) AS s, max(lon) AS e, max(lat) AS n '
            'FROM photo_capture WHERE project_id = :project AND lat IS NOT NULL'
        ),
        {'project': project_id},
    )
    row = result.one()
    return None if row.w is None else (row.w, row.s, row.e, row.n)


async def count_matching_photos(
    session: AsyncSession, project_id: uuid.UUID, flt: PhotoFilterSql, *, located: bool
) -> int:
    """The photos matching ``flt`` that have a stored position (``located``; ``flt`` built with
    ``key='c.photo_key', capture='c'``) or none (``key='p.photo_key', capture='c'``)."""
    if located:
        where, params = _located_where(flt, None)
        head = 'SELECT count(*) FROM photo_capture c WHERE c.project_id = :project AND c.lat IS NOT NULL'
    else:
        where, params = _unlocated_where(flt)
        head = (
            'SELECT count(*) FROM photos p LEFT JOIN photo_capture c ON c.photo_key = p.photo_key '
            'WHERE p.project_id = :project AND c.lat IS NULL'
        )
    conds = ''.join(f' AND {w}' for w in where)
    result = await session.execute(text(head + conds), {**params, 'project': project_id})  # nosec B608
    return int(result.scalar_one())


@dataclass(frozen=True)
class PhotoSource:
    """What a file route needs of a photo: its key and content (``content_sha256`` is ``None`` for a
    photo not hashed yet) and its stored size."""

    photo_key: int
    image_id: str
    storage_key: str
    size_bytes: int
    imohash: str
    content_sha256: str | None
    width: int
    height: int


@dataclass(frozen=True)
class CropSource:
    """An item's photo and its own box."""

    photo: PhotoSource
    item_key: int
    bbox: tuple[float, float, float, float]
    geometry_revision: int


_PHOTO_COLUMNS = (
    'p.photo_key, p.image_id, p.storage_key, p.size_bytes, p.imohash, p.content_sha256, '
    'p.width, p.height'
)


def _photo_source(row: Any) -> PhotoSource:
    sha = row['content_sha256']
    return PhotoSource(
        photo_key=row['photo_key'],
        image_id=to_wire(row['image_id']),
        storage_key=row['storage_key'],
        size_bytes=row['size_bytes'],
        imohash=bytes(row['imohash']).hex(),
        content_sha256=None if sha is None else bytes(sha).hex(),
        width=row['width'],
        height=row['height'],
    )


async def photo_source(
    session: AsyncSession, project_id: uuid.UUID, image_id: uuid.UUID
) -> PhotoSource | None:
    """The photo of the wire id, through the unique index ``uq_photos_image_id``."""
    sql = (
        f'SELECT {_PHOTO_COLUMNS} FROM photos p WHERE p.project_id = :project AND p.image_id = :id'  # nosec B608
    )
    row = (
        (await session.execute(text(sql), {'project': project_id, 'id': image_id}))
        .mappings()
        .first()
    )
    return None if row is None else _photo_source(row)


async def crop_source(
    session: AsyncSession, project_id: uuid.UUID, crop_id: uuid.UUID
) -> CropSource | None:
    """The item of the wire id with its photo, by its unique crop id (``items``) and keys."""
    sql = (
        f'SELECT {_PHOTO_COLUMNS}, s.item_key, s.bbox, s.geometry_revision '  # nosec B608
        'FROM items i JOIN item_state s ON s.item_key = i.item_key '
        'JOIN photos p ON p.photo_key = s.photo_key '
        'WHERE i.project_id = :project AND i.crop_id = :id'
    )
    row = (
        (await session.execute(text(sql), {'project': project_id, 'id': crop_id}))
        .mappings()
        .first()
    )
    if row is None:
        return None
    x1, y1, x2, y2 = row['bbox']
    return CropSource(
        _photo_source(row), row['item_key'], (x1, y1, x2, y2), row['geometry_revision']
    )


async def region_bbox(
    session: AsyncSession, item_key: int, box_id: str
) -> tuple[float, float, float, float] | None:
    """The box ``box_id`` of the item (``uq_box_state_item_box``), whatever its state."""
    row = (
        await session.execute(
            text('SELECT bbox FROM box_state WHERE item_key = :item AND box_id = :box'),
            {'item': item_key, 'box': box_id},
        )
    ).first()
    if row is None:
        return None
    x1, y1, x2, y2 = row.bbox
    return (x1, y1, x2, y2)
