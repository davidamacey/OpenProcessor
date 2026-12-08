"""The filter fields a photo answers: its source, split, negative frame, capture time, position
and public id (15b P1, rows 24 and 30).

Every predicate is correlated on a photo key expression, so the one builder serves both places a
photo predicate is asked: the item filter (``key`` is ``s.photo_key``, the item's photo) and the
photo list and the map (``key`` is the list's own photo key, so a located photo with no item still
matches). A predicate that needs another table is an ``EXISTS`` on it by the photo key.

A position is asked of ``point(lon, lat)`` of the capture row with ``lat IS NOT NULL``, the expression and the
predicate of the GiST index X14, so the planner can prove the partial index
(https://www.postgresql.org/docs/18/gist.html,
https://www.postgresql.org/docs/18/indexes-expressional.html). The containment operators are not
leakproof, so the test runs inside a definer function that returns the bound project's photo keys
(PostgreSQL 18, "Row Security Policies"; :func:`in_box`). The location policy is applied by the
caller that knows it (``policy`` below); stored positions are already written under it.
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING, Any, Final, Literal

from src.db.queries.item_filter.scope import Binder, bind_project
from src.domain.location_policy import snap_box, snap_polygon
from src.domain.wire_ids import WireIdError, to_uuid


if TYPE_CHECKING:
    import uuid
    from collections.abc import Callable

    from src.db.queries.item_filter.scope import FilterScope
    from src.domain.geo_box import GeoBox
    from src.domain.item_filter import ItemFilter

FIELDS: Final = frozenset(
    {
        'source',
        'dataset_split',
        'on_negative_frame',
        'taken_from',
        'taken_to',
        'image_ids',
        'geo_bbox',
        'geo_polygon',
        'has_location',
    }
)

_NEVER = 'FALSE'
_CAP = 'cap'

PositionTable = Literal['photo_state', 'photo_capture']
# ``point <@ box`` and ``point <@ polygon`` are not leakproof, so under row-level security neither GiST
# index can serve them in the caller's statement; each table's definer function reads its own index for
# the bound project (``src/db/migrations/schema_0024/definer_reads.py``).
_BOX_FUNCTIONS: Final[dict[str, str]] = {
    'photo_state': 'op_state_photos_in_box',
    'photo_capture': 'op_capture_photos_in_box',
}


class PhotoBinder(Binder):
    """Binds ``pho<n>``, so a statement can hold these values beside the item filter's ``flt<n>``."""

    def bind(self, value: Any, *, cast: str | None = None) -> str:
        name = f'pho{len(self.params)}'
        self.params[name] = value
        return f'CAST(:{name} AS {cast})' if cast else f':{name}'


def _located(a: str) -> str:
    return f'{a}.lat IS NOT NULL'


def _on_capture(key: str, make: Callable[[str], list[str]], capture: str | None) -> str:
    """The conjuncts ``make(alias)`` as an ``EXISTS`` on the capture row of the photo ``key``; with
    the caller's own capture row ``capture`` they apply to it directly."""
    if capture is not None:
        return ' AND '.join(make(capture))
    where = ' AND '.join([f'{_CAP}.photo_key = {key}', *make(_CAP)])
    return f'EXISTS (SELECT 1 FROM photo_capture {_CAP} WHERE {where})'  # nosec B608  constant fragments; values are bound


def _taken(f: ItemFilter, b: Binder, a: str) -> str | None:
    """The capture-day band: the UTC time when the offset is known, else the local wall clock."""
    if f.taken_from is None and f.taken_to is None:
        return None
    if f.taken_from is not None and f.taken_to is not None and f.taken_from > f.taken_to:
        msg = f'taken_from ({f.taken_from}) is after taken_to ({f.taken_to})'
        raise ValueError(msg)
    bounds: list[tuple[str, object]] = []
    if f.taken_from is not None:
        bounds.append(('>=', dt.datetime.combine(f.taken_from, dt.time.min)))
    if f.taken_to is not None:
        bounds.append(('<', dt.datetime.combine(f.taken_to + dt.timedelta(days=1), dt.time.min)))
    out = []
    for column in ('taken_utc', 'taken_local'):
        terms = [f'{a}.{column} {op} {b.bind(value, cast="timestamp")}' for op, value in bounds]
        out.append(' AND '.join(terms))
    return f'(({out[0]}) OR ({a}.taken_utc IS NULL AND {out[1]}))'


def in_box(box: GeoBox, b: Binder, a: str, table: PositionTable) -> str:
    """The rows ``a`` of ``table`` whose position is inside ``box``, by the photo keys the table's
    definer function reads from its GiST index for the bound project."""
    function = _BOX_FUNCTIONS[table]

    def one(west: float, east: float) -> str:
        corner = [b.bind(v, cast='double precision') for v in (west, box.south, east, box.north)]
        shape = f'box(point({corner[0]}, {corner[1]}), point({corner[2]}, {corner[3]}))'
        return f'SELECT public.{function}({shape})'

    if box.west <= box.east:
        return f'{a}.photo_key IN ({one(box.west, box.east)})'
    # West of east: the box crosses the antimeridian (RFC 7946 section 5.2), so it is two boxes.
    return f'{a}.photo_key IN ({one(box.west, 180.0)} UNION ALL {one(-180.0, box.east)})'


def _in_polygon(ring: list[tuple[float, float]], b: Binder, a: str) -> str:
    """The capture rows ``a`` whose position is inside ``ring`` (the definer function of X14)."""
    path = '(' + ','.join(f'({lon!r},{lat!r})' for lon, lat in ring) + ')'
    shape = b.bind(path, cast='polygon')
    return f'{a}.photo_key IN (SELECT public.op_capture_photos_in_polygon({shape}))'


def _position(f: ItemFilter, b: Binder, policy: str, a: str) -> list[str]:
    """What the position asks of one capture row, or ``FALSE`` where the policy serves none."""
    out: list[str] = []
    if f.has_location is True:
        out.append(_NEVER if policy == 'drop' else _located(a))
    if f.geo_bbox is not None:
        box = snap_box(f.geo_bbox, policy)
        out.append(
            _NEVER if box is None else f'{_located(a)} AND {in_box(box, b, a, "photo_capture")}'
        )
    if f.geo_polygon is not None:
        ring = snap_polygon(f.geo_polygon, policy)
        out.append(_NEVER if ring is None else f'{_located(a)} AND {_in_polygon(ring, b, a)}')
    return out


def photo_clauses(
    f: ItemFilter,
    b: Binder,
    *,
    key: str,
    photo: str | None = None,
    capture: str | None = None,
    policy: str = 'store',
    project: uuid.UUID | None = None,
) -> list[str]:
    """The conjuncts of this module's fields about the photo ``key`` names.

    ``photo`` is the alias of an enclosing ``photos`` row when the caller has one (the photo list),
    so ``source`` is a plain comparison; without it the source is asked by ``EXISTS``. ``capture``
    is the alias of an enclosing ``photo_capture`` row (the map), so the position and the capture
    day are plain comparisons on it. ``project`` is the bound project: a lookup by public id names it
    (``uq_photos_image_id`` leads with ``project_id``, so the key list is an index condition under the
    row policy).

    Raises:
        ValueError: an inverted date band, an image id that is not 32 hex digits, or image ids with no
            bound project.
    """
    out: list[str] = []
    if f.image_ids:
        try:
            ids = sorted({to_uuid(i) for i in f.image_ids})
        except WireIdError as exc:
            raise ValueError(str(exc)) from exc
        bound = bind_project(project, b, field='image_ids')
        wanted = b.bind(ids, cast='uuid[]')
        out.append(
            f'{key} = ANY(ARRAY(SELECT photo_key FROM photos WHERE project_id = {bound} AND image_id = ANY({wanted})))'  # nosec B608  constant fragments; values are bound
        )
    if f.source:
        if photo is not None:
            out.append(f'{photo}.source = {b.bind(f.source)}')
        else:
            exists = f'SELECT 1 FROM photos x WHERE x.photo_key = {key} AND x.source = {b.bind(f.source)}'  # nosec B608  constant fragments; values are bound
            out.append(f'EXISTS ({exists})')
    for column, wanted_value in (('dataset_split', f.dataset_split),):
        if wanted_value:
            out.append(
                f'EXISTS (SELECT 1 FROM photo_provenance pv WHERE pv.photo_key = {key} '
                f'AND pv.{column} = {b.bind(wanted_value)})'  # nosec B608  constant fragments; values are bound
            )
    if f.on_negative_frame is not None:
        negative = "pv.label_state = 'negative'"
        marked = (
            f'EXISTS (SELECT 1 FROM photo_provenance pv WHERE pv.photo_key = {key} AND {negative})'  # nosec B608  constant fragments; values are bound
        )
        out.append(marked if f.on_negative_frame else f'NOT {marked}')

    def on_row(a: str) -> list[str]:
        taken = _taken(f, b, a)
        return [*_position(f, b, policy, a), *([] if taken is None else [taken])]

    if (
        f.geo_bbox is not None
        or f.geo_polygon is not None
        or f.has_location is True
        or (f.taken_from is not None or f.taken_to is not None)
    ):
        out.append(_on_capture(key, on_row, capture))
    if f.has_location is False and policy != 'drop':
        out.append(f'NOT {_on_capture(key, lambda a: [_located(a)], capture)}')
    return out


def clauses(f: ItemFilter, scope: FilterScope, b: Binder) -> list[str]:
    """The photo fields of the item filter, asked of the item's photo, under the project's
    location policy (``scope`` carries it when a location field is set)."""
    return photo_clauses(
        f, b, key='s.photo_key', policy=scope.location_policy or 'store', project=scope.project_id
    )


def split_photo_fields(f: ItemFilter) -> tuple[ItemFilter, ItemFilter]:
    """``(photo part, item part)``: ``f`` with only the fields of this module, and ``f`` without
    them. The photo list asks the first of ``photos`` and the second of the items."""
    blank = type(f)()
    photo = blank.model_copy(update={name: getattr(f, name) for name in FIELDS})
    items = f.model_copy(update={name: getattr(blank, name) for name in FIELDS})
    return photo, items
