"""The location family: whether a photo has a position, and the box it falls in.

Asked of ``photo_state s`` under the project's ``location_policy``, as the item filter's
:func:`~src.db.queries.item_filter.photos.photo_clauses` does: under ``drop`` no photo has a position;
under ``store_coarse`` a drawn box is widened to the coarse grid. A box that keeps photos out (an exclusion
rule) is never narrowed by the policy: it reads the rows the purge has yet to remove under ``drop``, and it
covers the rounded positions, under ``store`` too (they stay rounded when the policy is set back). A box is asked of ``point(lon, lat)``
with ``lat IS NOT NULL``, the expression and predicate of the GiST index ``ix_photo_state_location``
(https://www.postgresql.org/docs/18/gist.html). Every test is null-free.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.db.queries.item_filter.photos import in_box
from src.db.queries.library_filter.objects import hides
from src.domain.geo_box import GeoBox
from src.domain.library_rules_schema import RuleFieldSpecRow
from src.domain.location_policy import COARSE_DECIMALS, DEFAULT_LOCATION_POLICY, snap_box


if TYPE_CHECKING:
    from src.db.queries.item_filter.scope import Binder, FilterScope
    from src.domain.library_filter import LibraryFilterSpec

FIELDS = frozenset({'has_location', 'geo_bbox'})
RULE_FIELDS = (RuleFieldSpecRow('has_location', 'Has a location', 'bool', ('is',)),)

_LOCATED = 's.lat IS NOT NULL'
# a position on the coarse grid: one the location policy rounded
_ROUNDED = ' AND '.join(
    f's.{c} = round(s.{c}::numeric, {COARSE_DECIMALS})::float8' for c in ('lat', 'lon')
)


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


def _inside(box: GeoBox, b: Binder) -> str:
    return in_box(box, b, 's', 'photo_state')


def _kept_out(drawn: GeoBox, policy: str, b: Binder) -> str:
    """The photos a box keeps out: never fewer than the drawn box held before positions were rounded."""
    wide = snap_box(drawn, 'store_coarse')
    if wide is None:
        msg = 'a coarse box is never empty'
        raise ValueError(msg)
    covered = f'{_LOCATED} AND {_inside(wide, b)}'
    if policy != 'store':
        return covered
    return f'{covered} AND ({_inside(drawn, b)} OR ({_ROUNDED}))'


def in_bbox(bbox: tuple[float, ...], scope: FilterScope, b: Binder) -> str:
    """The located photos inside ``bbox`` (west, south, east, north; west of east crosses the
    antimeridian): as the policy lets an area be asked (nothing under ``drop``), or, for a box that keeps
    photos out, every one it may have held."""
    west, south, east, north = bbox
    drawn = GeoBox(west=west, south=south, east=east, north=north)
    if hides(scope):
        # with no position kept, no photo can be shown to be outside the box
        return 'TRUE' if _policy(scope) == 'drop' else _kept_out(drawn, _policy(scope), b)
    box = snap_box(drawn, _policy(scope))
    return 'FALSE' if box is None else f'{_LOCATED} AND {_inside(box, b)}'


def clauses(f: LibraryFilterSpec, scope: FilterScope, b: Binder) -> list[str]:
    """``has_location`` and ``geo_bbox`` of ``f``."""
    out: list[str] = []
    if f.has_location is not None:
        out.append(condition('has_location', 'is', f.has_location, scope, b))
    if f.geo_bbox is not None:
        out.append(in_bbox(f.geo_bbox, scope, b))
    return out
