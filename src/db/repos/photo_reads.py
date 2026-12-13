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
from typing import TYPE_CHECKING, Any, Final, NamedTuple

from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.types import BigInteger, Uuid

from src.db.queries.item_filter import item_filter_sql, set_fields, visibility_clauses
from src.db.queries.item_filter.near_dups import (
    photo_clauses as near_dup_photo_clauses,
    split_group_fields,
)
from src.db.queries.item_filter.photos import PhotoBinder, in_box, photo_clauses, split_photo_fields
from src.db.queries.keyset import before_clause, before_segments, column_label, order_terms
from src.db.queries.totals import scalar_in_budget
from src.domain.derived_keys import cache_key
from src.domain.item_geometry import crop_revision
from src.domain.list_totals import COUNT_BUDGET_MS, Total
from src.domain.storage_keys import make_key
from src.domain.wire_ids import to_uuid, to_wire


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter import FilterScope
    from src.db.queries.keyset import SortSpec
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
    group_part, item_part = split_group_fields(item_part)
    binder = PhotoBinder()
    conjuncts = photo_clauses(
        photo_part,
        binder,
        key=key,
        photo=photo,
        capture=capture,
        policy=scope.location_policy or 'store',
        project=scope.project_id,
    )
    conjuncts.extend(near_dup_photo_clauses(group_part, binder, key=key, project=scope.project_id))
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


def _conditions(flt: PageFilter) -> list[str]:
    """The conjuncts every statement over the photo list shares: the project, the photo and counts
    parts and the item semi-join."""
    conds = ['p.project_id = :project', *flt.photo, *flt.counts]
    if flt.items:
        conds.append(
            'EXISTS (SELECT 1 FROM item_state s WHERE s.photo_key = p.photo_key '  # nosec B608
            f'AND s.project_id = :project AND {flt.items})'
        )
    return conds


_COUNTS_NOW = """
  SELECT coalesce(sum(n.n), 0)::int AS items, coalesce(sum(n.labeled), 0)::int AS labeled,
         coalesce(sum(n.validated), 0)::int AS validated,
         coalesce(sum(n.unlabeled), 0)::int AS unlabeled,
         coalesce(sum(n.in_holdout), 0)::int AS in_holdout
  FROM photo_counts_now n WHERE n.photo_key = p.photo_key"""
# The stored counts leave the held-out items out of ``items`` (they have their own column), so a
# request that shows the test set counts the page's own photos from their items: one probe of
# ``ix_item_state_photo_rank`` per photo of the page, the lookup the boxes lateral already does.
_COUNTS_WITH_TEST = """
  SELECT count(*) FILTER (WHERE NOT s.excluded)::int AS items,
         count(*) FILTER (WHERE NOT s.excluded AND s.class_id IS NOT NULL)::int AS labeled,
         count(*) FILTER (WHERE NOT s.excluded AND s.class_validated)::int AS validated,
         count(*) FILTER (WHERE NOT s.excluded AND s.class_id IS NULL)::int AS unlabeled,
         count(*) FILTER (WHERE NOT s.excluded AND s.holdout)::int AS in_holdout
  FROM item_state s WHERE s.photo_key = p.photo_key"""


def _counts_lateral(include_test: bool) -> str:
    return _COUNTS_WITH_TEST if include_test else _COUNTS_NOW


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
    conds = [*_conditions(flt), segment.keyset_sql]
    if kind == 'taken' and seg == 'v':
        conds.append('c.project_id = :project')
    if kind == 'counts':
        conds.append('pc.project_id = :project')
    inner = (
        f'SELECT p.photo_key, {segment.select_list} {_from(kind, seg, counts=needs_counts)} '
        f'WHERE {" AND ".join(c for c in conds if c)} ORDER BY {segment.order_sql} LIMIT :lim'
    )
    sql = f"""
SELECT {segment.key_labels}, p.photo_key, p.image_id, p.content_sha256, p.imohash, p.source, p.source_identifier, p.storage_key,
       p.width, p.height, p.created_at, c.taken_local, c.taken_utc, (c.lat IS NOT NULL) AS located,
       k.items, k.labeled, k.validated, k.unlabeled, k.in_holdout, b.item_keys
FROM ({inner}) pg
JOIN photos p ON p.photo_key = pg.photo_key
LEFT JOIN photo_capture c ON c.photo_key = p.photo_key
LEFT JOIN LATERAL ({_counts_lateral(include_test)}) k ON true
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
    return sql, params


async def count_photos(
    session: AsyncSession,
    project_id: uuid.UUID,
    flt: PageFilter,
    *,
    cap: int,
    budget_ms: int = COUNT_BUDGET_MS,
) -> Total:
    """P4 over photos: how many photos match ``flt``, counted up to ``cap + 1`` inside ``budget_ms``
    (a savepoint keeps the page's transaction usable when the count runs over)."""
    join = ' JOIN photo_counts pc ON pc.photo_key = p.photo_key' if flt.counts else ''
    inner = f'SELECT 1 FROM photos p{join} WHERE {" AND ".join(_conditions(flt))} LIMIT :cap_plus'  # nosec B608
    statement = text(f'SELECT count(*) FROM ({inner}) t')  # nosec B608
    n = await scalar_in_budget(
        session, statement, {**flt.params, 'project': project_id, 'cap_plus': cap + 1}, budget_ms
    )
    return Total.not_counted() if n is None else Total.of_count(int(n), cap)


_LOCATE_FROM = (
    'FROM photos p LEFT JOIN photo_capture c ON c.photo_key = p.photo_key '
    'LEFT JOIN photo_counts pc ON pc.photo_key = p.photo_key'
)


@dataclass(frozen=True)
class PhotoLocation:
    """What locating a photo reads: its own sort row (``None`` when it is absent or filtered out),
    the photos before it counted to the cap and the row right before it."""

    exists: bool
    own: Mapping[str, Any] | None = None
    before: Total | None = None
    previous: Mapping[str, Any] | None = None


async def locate_photo(
    session: AsyncSession,
    project_id: uuid.UUID,
    image_id: uuid.UUID,
    sort: SortSpec,
    flt: PageFilter,
    *,
    cap: int,
) -> PhotoLocation:
    """P5 over photos: the photo (``uq_photos_image_id``, then the filter), the matching photos
    before it counted to ``cap`` and the one right before it (with the id and content key its
    picture url is built from)."""
    base = {**flt.params, 'project': project_id}
    present = await session.execute(
        text('SELECT 1 FROM photos WHERE project_id = :project AND image_id = :image_id'),
        {'project': project_id, 'image_id': image_id},
    )
    if present.first() is None:
        return PhotoLocation(exists=False)
    conds = _conditions(flt)
    head = (
        'SELECT p.photo_key, p.image_id, p.content_sha256, p.imohash, '
        f'{sort.select_list()} {_LOCATE_FROM} WHERE '
    )
    own = (
        await session.execute(
            text(head + ' AND '.join([*conds, 'p.image_id = :image_id'])),  # nosec B608
            {**base, 'image_id': image_id},
        )
    ).first()
    if own is None:
        return PhotoLocation(exists=True)
    row = dict(own._mapping)
    values = [row[column_label(i)] for i in range(len(sort.keys))]
    before = before_clause(sort, values)
    ahead = [*conds, before.sql]
    params = {**base, **before.params}
    counted = text(
        f'SELECT count(*) FROM (SELECT 1 {_LOCATE_FROM} WHERE {" AND ".join(ahead)} LIMIT :cap_plus) t'  # nosec B608
    )
    n = await scalar_in_budget(session, counted, {**params, 'cap_plus': cap + 1}, COUNT_BUDGET_MS)
    rank = Total.not_counted() if n is None else Total.of_count(int(n), cap)
    previous = None
    if rank.n or rank.unknown:
        for seg, keyset in before_segments(sort, values):
            found = (
                await session.execute(
                    text(
                        head
                        + ' AND '.join([*conds, keyset.sql])  # nosec B608
                        + f' ORDER BY {order_terms(sort, seg, reverse=True)} LIMIT 1'
                    ),
                    {**base, **keyset.params},
                )
            ).first()
            if found is not None:
                previous = dict(found._mapping)
                break
    return PhotoLocation(exists=True, own=row, before=rank, previous=previous)


@dataclass(frozen=True)
class PhotoRow:
    """One photo of a page with the facts its card serves."""

    photo_key: int
    image_id: str
    cache_key: str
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
    values = {n: row[n] for n in names if n != 'cache_key'}
    values['image_id'] = to_wire(row['image_id'])
    values['cache_key'] = cache_key(row['content_sha256'], row['imohash'])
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
    cache_key: str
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
SELECT p.photo_key, p.image_id, p.content_sha256, p.imohash, p.source, p.source_identifier,
       p.storage_key, p.width, p.height, p.created_at, c.taken_local, c.taken_utc, c.lat, c.lon, c.location_precision,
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
    values = {
        n: row[n] for n in PhotoDetail.__dataclass_fields__ if n not in ('items_total', 'cache_key')
    }
    values['image_id'] = to_wire(row['image_id'])
    values['cache_key'] = cache_key(row['content_sha256'], row['imohash'])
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


def map_grid_statement(
    *,
    box_sql: str,
    where: Sequence[str],
    coarse: bool,
    with_pin: bool,
    source: str = 'photo_capture',
    alias: str = 'c',
) -> str:
    """P15: the cells of the zoom ``:z`` over the located photos matching ``where`` (conjuncts over
    ``alias``), inside ``box_sql`` (a condition over ``alias``), at most ``:cells + 1`` of them. A
    coarse policy rounds the centroids in the statement. ``with_pin`` adds the photo of a cell
    (``pin``, meaningful when the cell holds one: the finest zoom). ``source`` is the table read:
    ``photo_capture`` (the position the file carried) or, for the library, ``photo_state`` (the
    position after the edits and geotags), ``alias`` its name in ``where``."""
    c = alias
    lat, lon = f'avg({c}.lat)', f'avg({c}.lon)'
    if coarse:
        lat, lon = f'round({lat}::numeric, 2)::float8', f'round({lon}::numeric, 2)::float8'
    pin = f'min({c}.photo_key)' if with_pin else 'NULL::bigint'
    conds = [f'{c}.project_id = :project', f'{c}.lat IS NOT NULL', box_sql, *where]
    cell = f'floor(({c}.lon + 180) / 360 * pow(2, :z))::int AS x, '
    cell += f'floor((1 - ln(tan(radians({c}.lat)) + 1 / cos(radians({c}.lat))) / pi()) / 2 '
    cell += '* pow(2, :z))::int AS y'
    where = ' AND '.join(conds)
    select = f'SELECT {cell}, count(*) AS n, {lat} AS clat, {lon} AS clon, {pin} AS pin '
    return select + f'FROM {source} {c} WHERE {where} GROUP BY 1, 2 LIMIT :cells'  # nosec B608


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
        where.append(in_box(box, binder, 'c', 'photo_capture'))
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


async def pin_media_kinds(session: AsyncSession, photo_keys: Sequence[int]) -> dict[int, str]:
    """The media kind (``photo`` or ``video``) of the photos ``photo_keys`` (one statement, the primary key)."""
    if not photo_keys:
        return {}
    result = await session.execute(
        text('SELECT photo_key, media_kind FROM photos WHERE photo_key = ANY(:keys)'),
        {'keys': sorted(set(photo_keys))},
    )
    return {r.photo_key: r.media_kind for r in result}


async def pin_image_ids(session: AsyncSession, photo_keys: Sequence[int]) -> dict[int, str]:
    """The wire ids of the photos ``photo_keys`` (one statement, the primary key)."""
    if not photo_keys:
        return {}
    result = await session.execute(
        text('SELECT photo_key, image_id FROM photos WHERE photo_key = ANY(:keys)'),
        {'keys': sorted(set(photo_keys))},
    )
    return {r.photo_key: to_wire(r.image_id) for r in result}


class PictureRef(NamedTuple):
    """A photo as its picture urls need it: the wire id and the content cache key (``c=``)."""

    image_id: str
    cache_key: str


def picture_of(row: Mapping[Any, Any]) -> PictureRef:
    """The :class:`PictureRef` of a photo row that carries ``image_id``, ``content_sha256`` and ``imohash``."""
    return PictureRef(to_wire(row['image_id']), cache_key(row['content_sha256'], row['imohash']))


PIN_PICTURES_SQL = text(
    'SELECT photo_key, image_id, content_sha256, imohash FROM photos WHERE photo_key = ANY(:keys)'
)
PICTURES_BY_ID_SQL = text(
    'SELECT image_id, content_sha256, imohash FROM photos '
    'WHERE project_id = :project AND image_id = ANY(:ids)'
)


CROP_PICTURES_SQL = text(
    'SELECT i.crop_id, s.bbox, p.content_sha256, p.imohash FROM items i '
    'JOIN item_state s ON s.item_key = i.item_key '
    'JOIN photos p ON p.photo_key = i.photo_key '
    'WHERE i.project_id = :project AND i.crop_id = ANY(:ids)'
)


class CropPicture(NamedTuple):
    """An item as its crop urls need it: the content cache key of its photo (``c=``) and the digest of
    its box (``v=``)."""

    cache_key: str
    revision: int


async def pin_pictures(
    session: AsyncSession, photo_keys: Sequence[int | None]
) -> dict[int, PictureRef]:
    """The wire id and cache key of the photos ``photo_keys`` (one statement, the primary key): what
    a cover or neighbour url is built from. A ``None`` (a group with no photo to show) is left out."""
    wanted = sorted({k for k in photo_keys if k is not None})
    if not wanted:
        return {}
    result = await session.execute(PIN_PICTURES_SQL, {'keys': wanted})
    return {r.photo_key: picture_of(r._mapping) for r in result}


async def pictures_by_image_id(
    session: AsyncSession, project_id: uuid.UUID, image_ids: Sequence[str]
) -> dict[str, PictureRef]:
    """The cache key of the photos among the wire ids ``image_ids``, by wire id (one statement,
    ``uq_photos_image_id``): what the url of a photo a document names by id is built from."""
    wanted = sorted({to_uuid(i) for i in image_ids})
    if not wanted:
        return {}
    result = await session.execute(PICTURES_BY_ID_SQL, {'project': project_id, 'ids': wanted})
    return {
        to_wire(r.image_id): PictureRef(to_wire(r.image_id), cache_key(r.content_sha256, r.imohash))
        for r in result
    }


async def crop_pictures(
    session: AsyncSession, project_id: uuid.UUID, crop_ids: Sequence[str]
) -> dict[str, CropPicture]:
    """``{crop id: CropPicture}`` of the items among the wire ids (one statement, ``uq_items_crop_id``,
    then the item's and the photo's primary keys): what the url of a crop is built from."""
    wanted = sorted({to_uuid(c) for c in crop_ids})
    if not wanted:
        return {}
    result = await session.execute(CROP_PICTURES_SQL, {'project': project_id, 'ids': wanted})
    return {
        to_wire(r.crop_id): CropPicture(
            cache_key(r.content_sha256, r.imohash), crop_revision(r.bbox)
        )
        for r in result
    }


async def crop_cache_keys(
    session: AsyncSession, project_id: uuid.UUID, crop_ids: Sequence[str]
) -> dict[str, str]:
    """``{crop id: cache key of its photo's content}``: :func:`crop_pictures` for a url that carries no
    box digest (a region close-up, a near-duplicate member)."""
    pictures = await crop_pictures(session, project_id, crop_ids)
    return {crop: p.cache_key for crop, p in pictures.items()}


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
            'AND c.project_id = :project WHERE p.project_id = :project AND c.lat IS NULL'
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
    media_kind: str = 'photo'
    """``video`` for a registered video: its thumbnails are cut from its poster, never from the file."""
    locked: bool = False
    """The photo is in the person's locked folder: a file route sends it to an unlocked session only."""


@dataclass(frozen=True)
class CropSource:
    """An item's photo and its own box."""

    photo: PhotoSource
    item_key: int
    bbox: tuple[float, float, float, float]
    detector_class_name: str | None
    detector_confidence: float | None

    @property
    def crop_revision(self) -> int:
        """What a vector of this box is stored against (:func:`src.domain.item_geometry.crop_revision`)."""
        return crop_revision(self.bbox)


_PHOTO_COLUMNS = (
    'p.photo_key, p.image_id, p.storage_key, p.size_bytes, p.imohash, p.content_sha256, '
    'p.width, p.height, p.media_kind, '
    'COALESCE((SELECT ps.locked FROM photo_state ps WHERE ps.photo_key = p.photo_key), false) AS locked'
)


def photo_source_of(row: Any) -> PhotoSource:
    """The :class:`PhotoSource` of a row that selected the photo columns (``locked`` included)."""
    sha = row['content_sha256']
    return PhotoSource(
        photo_key=row['photo_key'],
        image_id=to_wire(row['image_id']),
        storage_key=make_key(*row['storage_key'].split('/')),
        size_bytes=row['size_bytes'],
        imohash=bytes(row['imohash']).hex(),
        content_sha256=None if sha is None else bytes(sha).hex(),
        width=row['width'],
        height=row['height'],
        media_kind=row['media_kind'],
        locked=bool(row['locked']),
    )


PHOTO_SOURCES_SQL = text(
    f'SELECT {_PHOTO_COLUMNS} FROM photos p WHERE p.project_id = :project AND p.image_id = ANY(:ids)'  # nosec B608
).bindparams(bindparam('ids', type_=ARRAY(Uuid())))
"""A few photos by their public ids, through ``uq_photos_image_id`` (the compare view reads two to four)."""


async def photo_sources(
    session: AsyncSession, project_id: uuid.UUID, image_ids: Sequence[uuid.UUID]
) -> dict[uuid.UUID, PhotoSource]:
    """The photos of the wire ids that the project holds, by id (an id it does not hold has no entry)."""
    rows = await session.execute(PHOTO_SOURCES_SQL, {'project': project_id, 'ids': list(image_ids)})
    return {row['image_id']: photo_source_of(row) for row in rows.mappings()}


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
    return None if row is None else photo_source_of(row)


PHOTO_SOURCES_BY_KEY_SQL = text(
    f'SELECT {_PHOTO_COLUMNS} FROM photos p WHERE p.project_id = :project AND p.photo_key = ANY(:keys)'  # nosec B608
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))
"""A few photos by their primary key (the burned-copy job reads the photos of its copies)."""


async def photo_sources_by_key(
    session: AsyncSession, project_id: uuid.UUID, photo_keys: Sequence[int]
) -> dict[int, PhotoSource]:
    """The photos among ``photo_keys`` that the project holds, by key."""
    rows = await session.execute(
        PHOTO_SOURCES_BY_KEY_SQL, {'project': project_id, 'keys': list(photo_keys)}
    )
    return {row['photo_key']: photo_source_of(row) for row in rows.mappings()}


_CROP_SOURCES_SQL = text(
    f'SELECT {_PHOTO_COLUMNS}, i.crop_id, s.item_key, s.bbox, '  # nosec B608
    's.detector_class_name, s.detector_confidence '
    'FROM items i JOIN item_state s ON s.item_key = i.item_key '
    'JOIN photos p ON p.photo_key = s.photo_key '
    'WHERE i.project_id = :project AND i.crop_id = ANY(:ids)'
)


async def crop_sources(
    session: AsyncSession, project_id: uuid.UUID, crop_ids: Sequence[str]
) -> dict[str, CropSource]:
    """``{crop id: item with its photo and box}`` of the items among the wire ids: one statement
    through the unique crop id (``uq_items_crop_id``), then the two primary keys."""
    wanted = sorted({to_uuid(c) for c in crop_ids})
    if not wanted:
        return {}
    result = await session.execute(_CROP_SOURCES_SQL, {'project': project_id, 'ids': wanted})
    found: dict[str, CropSource] = {}
    for row in result.mappings():
        x1, y1, x2, y2 = row['bbox']
        found[to_wire(row['crop_id'])] = CropSource(
            photo_source_of(row),
            row['item_key'],
            (x1, y1, x2, y2),
            row['detector_class_name'],
            row['detector_confidence'],
        )
    return found


async def crop_source(
    session: AsyncSession, project_id: uuid.UUID, crop_id: uuid.UUID
) -> CropSource | None:
    """The item of the wire id with its photo: :func:`crop_sources` of one id."""
    wire = to_wire(crop_id)
    return (await crop_sources(session, project_id, [wire])).get(wire)


async def photo_storage_keys(
    session: AsyncSession, project_id: uuid.UUID, image_ids: Sequence[str]
) -> dict[str, str]:
    """``{image id: storage key}`` of the photos among the wire ids (one statement, ``uq_photos_image_id``)."""
    wanted = sorted({to_uuid(i) for i in image_ids})
    if not wanted:
        return {}
    result = await session.execute(
        text(
            'SELECT image_id, storage_key FROM photos '
            'WHERE project_id = :project AND image_id = ANY(:ids)'
        ),
        {'project': project_id, 'ids': wanted},
    )
    return {to_wire(r.image_id): make_key(*r.storage_key.split('/')) for r in result}


@dataclass(frozen=True)
class CropOfPhoto:
    """An item's photo (wire id and storage key) and its own box."""

    image_id: str
    storage_key: str
    bbox: tuple[float, float, float, float]


async def crops_of_photos(
    session: AsyncSession, project_id: uuid.UUID, crop_ids: Sequence[str]
) -> dict[str, CropOfPhoto]:
    """``{crop id: photo and box}`` of the items among the wire ids (one statement, ``items``' unique crop id)."""
    wanted = sorted({to_uuid(c) for c in crop_ids})
    if not wanted:
        return {}
    result = await session.execute(
        text(
            'SELECT i.crop_id, p.image_id, p.storage_key, s.bbox '
            'FROM items i JOIN item_state s ON s.item_key = i.item_key '
            'JOIN photos p ON p.photo_key = s.photo_key '
            'WHERE i.project_id = :project AND i.crop_id = ANY(:ids)'
        ),
        {'project': project_id, 'ids': wanted},
    )
    return {
        to_wire(r.crop_id): CropOfPhoto(
            to_wire(r.image_id), make_key(*r.storage_key.split('/')), tuple(r.bbox)
        )
        for r in result
    }


async def box_bboxes(
    session: AsyncSession, item_keys: Sequence[int]
) -> dict[int, list[tuple[float, float, float, float]]]:
    """The boxes of each item, whatever their state, in box order (one statement,
    ``uq_box_state_item_box`` by its ``item_key`` prefix)."""
    if not item_keys:
        return {}
    rows = await session.execute(
        text(
            'SELECT item_key, bbox FROM box_state WHERE item_key = ANY(:items) '
            'ORDER BY item_key, box_key'
        ),
        {'items': sorted(set(item_keys))},
    )
    found: dict[int, list[tuple[float, float, float, float]]] = {}
    for r in rows:
        x1, y1, x2, y2 = r.bbox
        found.setdefault(r.item_key, []).append((x1, y1, x2, y2))
    return found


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
