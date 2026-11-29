"""The objects family: the classes found in a photo, by name.

A class name is turned into its family (the class and every class merged into it) once per request
by :func:`src.db.repos.item_reads.resolve_scope`, one family per name (``LibraryScope.class_families``).
A test is an ``EXISTS`` over the photo's ``items`` (``ix_items_photo_key``) joined to their
``item_state`` (its primary key), so it is TRUE or FALSE, never NULL. A name the project's registry
does not know has an empty family and matches no photo.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

from src.db.queries.item_filter.scope import FilterScope
from src.domain.library_rules_schema import FacetSpec, RuleFieldSpecRow


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Mapping

    from src.db.queries.item_filter.scope import Binder
    from src.domain.library_filter import LibraryFilterSpec
    from src.domain.library_visibility import ActiveRule

FIELDS = frozenset({'class_name'})
RULE_FIELDS = (
    RuleFieldSpecRow(
        'class_name',
        'Objects',
        'string_list',
        ('contains_any', 'contains_all', 'contains_none'),
        facet=True,
    ),
)


# a photo's classes by the name of the class each merged class rolls into (a photo counts once per
# class however many of its items hold it)
FACETS = {
    'class_name': FacetSpec(
        'r.name',
        'r.name',
        'JOIN items i ON i.photo_key = s.photo_key '
        'JOIN item_state st ON st.item_key = i.item_key '
        'JOIN project_classes pc ON pc.project_id = s.project_id AND pc.class_id = st.class_id '
        'JOIN project_classes r ON r.project_id = pc.project_id '
        'AND r.class_id = COALESCE(pc.merged_into, pc.class_id)',
        'NOT r.deprecated',
        distinct=True,
    )
}


@dataclasses.dataclass(frozen=True)
class CalendarAlbumScope:
    """What the test of one calendar album needs besides its stored rule, read once per request."""

    album_key: int | None
    """The album's ``smart_album_key`` (the key its overrides hang on); ``None`` for an entry that has no
    album yet, whose photos are counted for a suggestion."""
    windows: Mapping[str, tuple[dt.datetime, dt.datetime]]
    """The wall-clock ``[lo, hi)`` of each calendar entry (by ``calendar_event_id``) its rule is ``during``;
    an entry that no longer exists has none."""
    meanings_on: bool
    """Whether the library's meanings are on: what the utility test of a created output depends on."""
    candidates: bool = False
    """Read the photos the album could take instead of the photos it holds: those of its rule that the
    created-output rules allow and that are not in it (a utility photo, or one the person took out)."""


@dataclasses.dataclass(frozen=True)
class LibraryScope(FilterScope):
    """The item filter's scope plus the family of each class name a library filter or rule names, and
    the stored rule of each smart album it names, the live person each person id it names stands
    for, and the library's enabled exclusion rules, all read once per request."""

    class_families: Mapping[str, tuple[int, ...]] = dataclasses.field(default_factory=dict)
    smart_album_rules: Mapping[str, Mapping[str, Any] | None] = dataclasses.field(
        default_factory=dict
    )
    """The stored rule of each smart album a filter names (``None``: no such smart album)."""
    person_keys: Mapping[str, int | None] = dataclasses.field(default_factory=dict)
    """The live person each person id a filter or rule names stands for, by its canonical wire id: the
    ``entity_key`` at the end of its merge chain, ``None`` for an id no person holds (deleted, forgotten
    or not a person)."""
    calendar_albums: Mapping[str, CalendarAlbumScope] = dataclasses.field(default_factory=dict)
    """The smart albums of kind ``calendar_album`` a filter names, by the id it names them with."""
    loaded_points: Mapping[str, bool] = dataclasses.field(default_factory=dict)
    """Each landmark id (``point:<GERS id>``) a filter or rule names, by its canonical id: whether the loaded
    places-of-interest set holds it. One that it lacks is refused (fail closed), never matched."""
    exclusion_rules: tuple[ActiveRule, ...] = ()
    """The library's enabled exclusion rules, each person rule bound to the live end of its person's
    merge chain: what the view and created clause sets of :mod:`src.domain.library_visibility` apply
    to every statement of the request."""
    stack_run_id: uuid.UUID | None = None
    """The current near-duplicate run at the image level (``None``: none yet): the run whose groups
    are the library's stacks, read once per request."""
    blur_max: float | None = None
    """The blur limit of the library's culling profile, the line the ``quality`` filter draws."""
    hide_low_quality: bool = False
    """The library setting ``hide_low_quality``: the timeline then keeps only photos at or above the
    blur limit."""
    today: dt.date | None = None
    """The library's day (its time zone's date), set once per request by ``library_scope``: the rule
    fields ``on_this_day`` and ``taken_within_days`` count from it. ``None`` (a scope that is not a
    library's) falls back to the database's own clock."""


def _names(value: Any) -> list[str]:
    if not isinstance(value, list) or not value or not all(isinstance(v, str) and v for v in value):
        msg = 'class_name: give a list of class names'
        raise ValueError(msg)
    return sorted(set(value))


def _holds(name: str, scope: FilterScope, b: Binder) -> str:
    families = scope.class_families if isinstance(scope, LibraryScope) else {}
    if name not in families:
        msg = f'class_name: {name!r} was not resolved for this request'
        raise ValueError(msg)
    family = families[name]
    if not family:
        return 'FALSE'
    return (
        'EXISTS (SELECT 1 FROM items i JOIN item_state st ON st.item_key = i.item_key '
        f'WHERE i.photo_key = s.photo_key AND st.class_id = ANY({b.bind(list(family), cast="integer[]")}))'  # nosec B608  constant fragments; values are bound
    )


def condition(field: str, op: str, value: Any, scope: FilterScope, b: Binder) -> str:
    """One null-free test of this family."""
    if field == 'class_name':
        tests = [_holds(n, scope, b) for n in _names(value)]
        if op == 'contains_any':
            return '(' + ' OR '.join(tests) + ')'
        if op == 'contains_all':
            return '(' + ' AND '.join(tests) + ')'
        if op == 'contains_none':
            return 'NOT (' + ' OR '.join(tests) + ')'
    msg = f'{field}: the operator {op!r} is not served'
    raise ValueError(msg)


def clauses(f: LibraryFilterSpec, scope: FilterScope, b: Binder) -> list[str]:
    """``class_name`` of ``f``: photos holding every class named."""
    if not f.class_name:
        return []
    return [condition('class_name', 'contains_all', list(f.class_name), scope, b)]
