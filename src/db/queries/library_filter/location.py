"""The location family: whether a photo has a position, and the box it falls in.

Asked of ``photo_state s`` under the project's ``location_policy``, as the item filter's
:func:`~src.db.queries.item_filter.photos.photo_clauses` does: under ``drop`` no photo has a position;
under ``store_coarse`` a drawn box is widened to the coarse grid. A box is asked of ``point(lon, lat)``
with ``lat IS NOT NULL``, the expression and predicate of the GiST index ``ix_photo_state_location``
(https://www.postgresql.org/docs/18/gist.html). Every test is null-free.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.db.queries.item_filter.photos import in_box
from src.domain.geo_box import GeoBox
from src.domain.library_rules_schema import RuleFieldSpecRow
from src.domain.location_policy import DEFAULT_LOCATION_POLICY, snap_box


if TYPE_CHECKING:
    from src.db.queries.item_filter.scope import Binder, FilterScope
    from src.domain.library_filter import LibraryFilterSpec

FIELDS = frozenset({'has_location', 'geo_bbox'})
RULE_FIELDS = (RuleFieldSpecRow('has_location', 'Has a location', 'bool', ('is',)),)

_LOCATED = 's.lat IS NOT NULL'


def _policy(scope: FilterScope) -> str:
    return scope.location_policy or DEFAULT_LOCATION_POLICY


def condition(field: str, op: str, value: Any, scope: FilterScope, b: Binder) -> str:
    """One null-free test of this family."""
    del b
    if field == 'has_location' and op == 'is':
        if not isinstance(value, bool):
            msg = 'has_location: give true or false'
            raise ValueError(msg)
        if _policy(scope) == 'drop':
            return 'TRUE' if value is False else 'FALSE'
        return _LOCATED if value else 's.lat IS NULL'
    msg = f'{field}: the operator {op!r} is not served'
    raise ValueError(msg)


def in_bbox(bbox: tuple[float, ...], scope: FilterScope, b: Binder) -> str:
    """The located photos inside ``bbox`` (west, south, east, north; west of east crosses the
    antimeridian), nothing under ``drop``."""
    west, south, east, north = bbox
    box = snap_box(GeoBox(west=west, south=south, east=east, north=north), _policy(scope))
    return 'FALSE' if box is None else f'{_LOCATED} AND {in_box(box, b, "s", "photo_state")}'


def clauses(f: LibraryFilterSpec, scope: FilterScope, b: Binder) -> list[str]:
    """``has_location`` and ``geo_bbox`` of ``f``."""
    out: list[str] = []
    if f.has_location is not None:
        out.append(condition('has_location', 'is', f.has_location, scope, b))
    if f.geo_bbox is not None:
        out.append(in_bbox(f.geo_bbox, scope, b))
    return out
