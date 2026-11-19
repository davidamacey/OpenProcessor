"""The filter fields a photo answers: its source, split, negative frame, capture time, position
and public id (15b P1, rows 24 and 30).

Every predicate is correlated on a photo key expression, so the one builder serves both places a
photo predicate is asked: the item filter (``key`` is ``s.photo_key``, the item's photo) and the
photo list and the map (``key`` is the list's own photo key, so a located photo with no item still
matches). A predicate that needs another table is an ``EXISTS`` on it by the photo key.

A position is asked of ``point(c.lon, c.lat)`` with ``c.lat IS NOT NULL``, the expression and the
predicate of the GiST index X14, so the planner can prove the partial index
(https://www.postgresql.org/docs/18/gist.html,
https://www.postgresql.org/docs/18/indexes-expressional.html). The location policy is applied by the
caller that knows it (``policy`` below); stored positions are already written under it.
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING, Final

from src.domain.location_policy import snap_box, snap_polygon
from src.domain.wire_ids import WireIdError, to_uuid


if TYPE_CHECKING:
    from src.db.queries.item_filter.scope import Binder, FilterScope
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

_LOCATED = 'c.lat IS NOT NULL'
_NEVER = 'FALSE'


def _on_capture(key: str, conjuncts: list[str]) -> str:
    where = ' AND '.join([f'c.photo_key = {key}', *conjuncts])
    return f'EXISTS (SELECT 1 FROM photo_capture c WHERE {where})'  # nosec B608  constant fragments; values are bound


def _taken(f: ItemFilter, b: Binder) -> str | None:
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
        terms = [f'c.{column} {op} {b.bind(value, cast="timestamp")}' for op, value in bounds]
        out.append(' AND '.join(terms))
    return f'(({out[0]}) OR (c.taken_utc IS NULL AND {out[1]}))'


def _in_box(box: GeoBox, b: Binder) -> str:
    def one(west: float, east: float) -> str:
        corner = [b.bind(v, cast='double precision') for v in (west, box.south, east, box.north)]
        return f'point(c.lon, c.lat) <@ box(point({corner[0]}, {corner[1]}), point({corner[2]}, {corner[3]}))'

    if box.west <= box.east:
        return one(box.west, box.east)
    # West of east: the box crosses the antimeridian (RFC 7946 section 5.2), so it is two boxes.
    return f'({one(box.west, 180.0)} OR {one(-180.0, box.east)})'


def _in_polygon(ring: list[tuple[float, float]], b: Binder) -> str:
    path = '(' + ','.join(f'({lon!r},{lat!r})' for lon, lat in ring) + ')'
    return f'point(c.lon, c.lat) <@ {b.bind(path, cast="polygon")}'


def _position(f: ItemFilter, b: Binder, policy: str) -> list[str]:
    """What the position asks of one capture row, or ``FALSE`` where the policy serves none."""
    out: list[str] = []
    if f.has_location is True:
        out.append(_NEVER if policy == 'drop' else _LOCATED)
    if f.geo_bbox is not None:
        box = snap_box(f.geo_bbox, policy)
        out.append(_NEVER if box is None else f'{_LOCATED} AND {_in_box(box, b)}')
    if f.geo_polygon is not None:
        ring = snap_polygon(f.geo_polygon, policy)
        out.append(_NEVER if ring is None else f'{_LOCATED} AND {_in_polygon(ring, b)}')
    return out


def photo_clauses(
    f: ItemFilter, b: Binder, *, key: str, photo: str | None = None, policy: str = 'store'
) -> list[str]:
    """The conjuncts of this module's fields about the photo ``key`` names.

    ``photo`` is the alias of an enclosing ``photos`` row when the caller has one (the photo list),
    so ``source`` is a plain comparison; without it the source is asked by ``EXISTS``.

    Raises:
        ValueError: an inverted date band or an image id that is not 32 hex digits.
    """
    out: list[str] = []
    if f.image_ids:
        try:
            ids = sorted({to_uuid(i) for i in f.image_ids})
        except WireIdError as exc:
            raise ValueError(str(exc)) from exc
        wanted = b.bind(ids, cast='uuid[]')
        out.append(
            f'{key} = ANY(ARRAY(SELECT photo_key FROM photos WHERE image_id = ANY({wanted})))'  # nosec B608  constant fragments; values are bound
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
    on_capture = [*_position(f, b, policy)]
    taken = _taken(f, b)
    if taken is not None:
        on_capture.append(taken)
    if on_capture:
        out.append(_on_capture(key, on_capture))
    if f.has_location is False and policy != 'drop':
        out.append(f'NOT {_on_capture(key, [_LOCATED])}')
    return out


def clauses(f: ItemFilter, scope: FilterScope, b: Binder) -> list[str]:
    """The photo fields of the item filter, asked of the item's photo."""
    del scope  # photo fields need no class family
    return photo_clauses(f, b, key='s.photo_key')


def split_photo_fields(f: ItemFilter) -> tuple[ItemFilter, ItemFilter]:
    """``(photo part, item part)``: ``f`` with only the fields of this module, and ``f`` without
    them. The photo list asks the first of ``photos`` and the second of the items."""
    blank = type(f)()
    photo = blank.model_copy(update={name: getattr(f, name) for name in FIELDS})
    items = f.model_copy(update={name: getattr(blank, name) for name in FIELDS})
    return photo, items
