"""The place family: where a photo was taken, by the place its position falls in.

Asked of the photo's ``photo_places`` row (primary key ``photo_key``; the lists and the filter read
``ix_photo_places_filter`` ``(project_id, country_code, admin1, geonames_id)``). A test is an
``EXISTS`` on that row, so it is TRUE or FALSE, never NULL. A ``point:<GERS id>`` value is resolved once per request (``LibraryScope.loaded_points``): a landmark the
loaded set lacks is refused, never read as another landmark. Several values of the ``place`` field
mean any of them (a photo is taken in one place). The facet ``place_country`` counts the photos of each
country, valued by the filter's own key.

The location policy reads two ways. A test that finds photos finds nothing finer than the policy serves:
no place at all under ``drop``, no town or landmark under ``store_coarse`` (the rows may still name it until
the purge ends). A test that keeps photos out (:func:`~src.db.queries.library_filter.objects.hides`: an
exclusion rule, ``contains_none``, a ``none`` group) never keeps fewer out: a town covers its region and a
landmark its surroundings where no town is kept, under every policy, since the rows the purge stripped stay
so when the policy is set back to ``store``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.db.queries.library_filter.objects import LibraryScope, hides
from src.domain.library_rules_schema import FacetSpec, RuleFieldSpecRow
from src.domain.location_policy import DEFAULT_LOCATION_POLICY, serves_places, serves_towns
from src.domain.place_keys import parse_place_key, parse_point_key
from src.domain.points_of_interest import POINT_NOT_LOADED, LandmarkNotLoadedError


# how far around a landmark a photo taken near it can lie once its position was rounded to the coarse grid:
# the 100 m within which a photo is near it, and half a grid step, with room for longitude far from the equator
_AROUND_DEG = 0.02


if TYPE_CHECKING:
    import uuid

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


def _loaded(point: uuid.UUID, key: str, scope: FilterScope) -> uuid.UUID:
    """``point``, the landmark of ``key``; refused when the loaded set lacks it."""
    resolved = scope.loaded_points if isinstance(scope, LibraryScope) else {}
    if str(point) not in resolved:
        msg = f'place: {key!r} was not resolved for this request'
        raise ValueError(msg)
    if not resolved[str(point)]:
        raise LandmarkNotLoadedError(POINT_NOT_LOADED.format(key=key))
    return point


def _one(key: str, scope: FilterScope, b: Binder) -> str:
    point = parse_point_key(key)
    if point is not None:
        return f'pp.point_gers_id = {b.bind(_loaded(point, key, scope), cast="uuid")}'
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


def _region_of_town(geonames_id: int | None, b: Binder) -> str:
    """The rows in the region of a town (its country where the town has none)."""
    return (
        'EXISTS (SELECT 1 FROM geo_places xg WHERE xg.geonames_id = '  # nosec B608  constant fragments; values are bound
        f'{b.bind(geonames_id, cast="integer")} AND xg.country_code = pp.country_code '
        'AND xg.admin1_code IS NOT DISTINCT FROM pp.admin1)'
    )


def _around(point: uuid.UUID, b: Binder) -> str:
    """The photos whose position lies around a landmark."""
    lon = 'abs(s.lon - gp.lon)'
    return (
        'EXISTS (SELECT 1 FROM geo_points gp WHERE gp.gers_id = '  # nosec B608  constant fragments; values are bound
        f'{b.bind(point, cast="uuid")} AND abs(s.lat - gp.lat) <= {_AROUND_DEG} '
        f'AND LEAST({lon}, 360 - {lon}) <= {_AROUND_DEG})'
    )


def _covering(key: str, scope: FilterScope, b: Binder) -> str:
    """The rows that may hold a photo of ``key``, for a test that keeps them out."""
    if not _names_a_town(key):
        return _one(key, scope, b)
    towns = serves_towns(scope.location_policy or DEFAULT_LOCATION_POLICY)
    point = parse_point_key(key)
    if point is None:
        geonames_id = parse_place_key(key).geonames_id
        region = _region_of_town(geonames_id, b)
        if not towns:
            return region
        return f'({_one(key, scope, b)} OR (pp.geonames_id IS NULL AND {region}))'
    around = _around(_loaded(point, key, scope), b)
    if not towns:
        return around
    return f'({_one(key, scope, b)} OR (pp.geonames_id IS NULL AND {around}))'


def _any_of(value: Any, scope: FilterScope, b: Binder, *, keeping_out: bool) -> str:
    if (
        not isinstance(value, list | tuple)
        or not value
        or not all(isinstance(v, str) for v in value)
    ):
        msg = 'place: give a list of place keys'
        raise ValueError(msg)
    policy = scope.location_policy or DEFAULT_LOCATION_POLICY
    keys = sorted(set(value))
    if keeping_out and not serves_places(policy):
        # no place is kept, so no photo can be shown to be outside one: every photo is left out
        return 'TRUE'
    if keeping_out:
        tests = ' OR '.join(_covering(k, scope, b) for k in keys)
    else:
        if not serves_towns(policy):
            keys = [k for k in keys if not _names_a_town(k)]
        if not (keys and serves_places(policy)):
            return 'FALSE'
        tests = ' OR '.join(_one(k, scope, b) for k in keys)
    return (
        'EXISTS (SELECT 1 FROM photo_places pp WHERE pp.photo_key = s.photo_key '  # nosec B608  constant fragments; values are bound
        f'AND pp.project_id = s.project_id AND ({tests}))'
    )


def condition(field: str, op: str, value: Any, scope: FilterScope, b: Binder) -> str:
    """One null-free test of this family."""
    if field == 'place' and op in ('contains_any', 'contains_none'):
        without = op == 'contains_none'
        found = _any_of(value, scope, b, keeping_out=without != hides(scope))
        return f'NOT {found}' if without else found
    msg = f'{field}: the operator {op!r} is not served'
    raise ValueError(msg)


def clauses(f: LibraryFilterSpec, scope: FilterScope, b: Binder) -> list[str]:
    """``place`` of ``f``: photos taken in any of the places named."""
    if not f.place:
        return []
    return [condition('place', 'contains_any', list(f.place), scope, b)]
