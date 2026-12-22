"""The place family: where a photo was taken, by the place its position falls in.

Asked of the photo's ``photo_places`` row (primary key ``photo_key``; the lists and the filter read
``ix_photo_places_filter`` ``(project_id, country_code, admin1, geonames_id)``). A test is an
``EXISTS`` on that row, so it is TRUE or FALSE, never NULL. A ``point:<GERS id>`` value is resolved once per request (``LibraryScope.loaded_points``): a landmark the
loaded set lacks is refused, never read as another landmark. Several values of the ``place`` field
mean any of them (a photo is taken in one place). Under ``drop`` no place is served, as no position
is, and under ``store_coarse`` a town or a landmark matches no photo (the rows may still name it until
the purge ends). The facet ``place_country`` counts the photos of each country, valued by the filter's own key.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.db.queries.library_filter.objects import LibraryScope
from src.domain.library_rules_schema import FacetSpec, RuleFieldSpecRow
from src.domain.location_policy import DEFAULT_LOCATION_POLICY, serves_places, serves_towns
from src.domain.place_keys import parse_place_key, parse_point_key
from src.domain.points_of_interest import POINT_NOT_LOADED, LandmarkNotLoadedError


if TYPE_CHECKING:
    from src.db.queries.item_filter.scope import Binder, FilterScope
    from src.domain.library_filter import LibraryFilterSpec

FIELDS = frozenset({'place'})
RULE_FIELDS = (
    RuleFieldSpecRow(
        'place', 'Place', 'string_list', ('contains_any', 'contains_none'), facet=False
    ),
)
FACETS = {
    'place_country': FacetSpec(
        "'country:' || pp.country_code",
        'pp.country_code',
        'JOIN photo_places pp ON pp.photo_key = s.photo_key AND pp.project_id = s.project_id',
        'pp.country_code IS NOT NULL',
    )
}


def _one(key: str, scope: FilterScope, b: Binder) -> str:
    point = parse_point_key(key)
    if point is not None:
        resolved = scope.loaded_points if isinstance(scope, LibraryScope) else {}
        if str(point) not in resolved:
            msg = f'place: {key!r} was not resolved for this request'
            raise ValueError(msg)
        if not resolved[str(point)]:
            raise LandmarkNotLoadedError(POINT_NOT_LOADED.format(key=key))
        return f'pp.point_gers_id = {b.bind(point, cast="uuid")}'
    parsed = parse_place_key(key)
    if parsed.level == 'country':
        return f'pp.country_code = {b.bind(parsed.country)}'
    if parsed.level == 'admin1':
        return (
            f'(pp.country_code = {b.bind(parsed.country)} AND pp.admin1 = {b.bind(parsed.admin1)})'
        )
    return f'pp.geonames_id = {b.bind(parsed.geonames_id, cast="integer")}'


def _names_a_town(key: str) -> bool:
    """Whether ``key`` is finer than a region: a town or a landmark."""
    return parse_point_key(key) is not None or parse_place_key(key).level == 'locality'


def _any_of(value: Any, scope: FilterScope, b: Binder) -> str:
    if (
        not isinstance(value, list | tuple)
        or not value
        or not all(isinstance(v, str) for v in value)
    ):
        msg = 'place: give a list of place keys'
        raise ValueError(msg)
    policy = scope.location_policy or DEFAULT_LOCATION_POLICY
    keys = sorted(set(value))
    if not serves_towns(policy):
        keys = [k for k in keys if not _names_a_town(k)]
    if not (keys and serves_places(policy)):
        return 'FALSE'
    tests = ' OR '.join(_one(v, scope, b) for v in keys)
    return (
        'EXISTS (SELECT 1 FROM photo_places pp WHERE pp.photo_key = s.photo_key '  # nosec B608  constant fragments; values are bound
        f'AND pp.project_id = s.project_id AND ({tests}))'
    )


def condition(field: str, op: str, value: Any, scope: FilterScope, b: Binder) -> str:
    """One null-free test of this family."""
    if field == 'place' and op in ('contains_any', 'contains_none'):
        found = _any_of(value, scope, b)
        return found if op == 'contains_any' else f'NOT {found}'
    msg = f'{field}: the operator {op!r} is not served'
    raise ValueError(msg)


def clauses(f: LibraryFilterSpec, scope: FilterScope, b: Binder) -> list[str]:
    """``place`` of ``f``: photos taken in any of the places named."""
    if not f.place:
        return []
    return [condition('place', 'contains_any', list(f.place), scope, b)]
