"""The library filter's families, its orders and the statements every library list is read with.

The registry pattern of the item filter (:mod:`src.db.queries.item_filter.registry`): a family is one
module of this package with its filter ``fields``, a ``clauses`` builder that makes one conjunct per
set field by calling its own ``condition`` (so a filter and a rule run the same SQL), and the
``rule_fields`` it serves. A field whose family has not landed is in ``PENDING`` and refuses with
:class:`~src.db.queries.item_filter.registry.FilterNotMovedError` (400), so a list never ignores a
predicate. A lane that fills a slot adds its module to ``FAMILIES`` and deletes its ``PENDING`` entry;
a lane that adds an order adds one line to ``ORDERS``.

Every statement reads ``photo_state s`` of the bound project; its WHERE is, in this order: the
project, the visibility list, the filter's families, the view clauses, the bucket narrowing, then
the keyset of the page (:mod:`src.db.queries.keyset`).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, Protocol

from src.db.queries.item_filter.registry import FilterNotMovedError
from src.db.queries.keyset import SortKey, SortSpec, keyset_clause, order_terms, sort_spec
from src.db.queries.library_filter import (
    calendar,
    capture,
    collections,
    colour,
    events,
    expressions,
    folders,
    location,
    media,
    media_kind,
    objects,
    people,
    place,
    plate_text,
    quality,
    size,
    stacks,
    text,
    time,
    utility,
    visibility,
)
from src.db.queries.library_filter.exclusions import ExclusionSql, rules_of
from src.db.queries.library_filter.meanings import utility_clause
from src.db.queries.library_filter.objects import CalendarAlbumScope, LibraryScope, negated
from src.domain.library_filter import set_fields
from src.domain.library_rules import (
    MEANING_FIELD,
    MEANING_LIKE,
    MEANING_MATCHES,
    SAVED_SEARCH_SENTENCE,
    holds_meaning,
    is_forgotten,
    validate_rule,
)
from src.domain.library_rules_schema import RuleFieldSpecRow
from src.domain.library_visibility import created_clauses


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.db.queries.item_filter.scope import Binder, FilterScope
    from src.domain.library_filter import LibraryFilterSpec
    from src.domain.library_rules_schema import FacetSpec


class _Clauses(Protocol):
    def __call__(self, f: LibraryFilterSpec, scope: FilterScope, b: Binder) -> list[str]: ...


class _Condition(Protocol):
    def __call__(self, field: str, op: str, value: Any, scope: FilterScope, b: Binder) -> str: ...


@dataclass(frozen=True)
class LibraryFamily:
    """One family: the filter fields it answers, their clauses, one rule condition, its rule fields."""

    fields: frozenset[str]
    clauses: _Clauses
    condition: _Condition
    rule_fields: tuple[RuleFieldSpecRow, ...]
    facets: Mapping[str, FacetSpec] = field(default_factory=dict)


FAMILIES: dict[str, LibraryFamily] = {
    'time': LibraryFamily(time.FIELDS, time.clauses, time.condition, time.RULE_FIELDS, time.FACETS),
    'visibility': LibraryFamily(
        visibility.FIELDS, visibility.clauses, visibility.condition, visibility.RULE_FIELDS
    ),
    'collections': LibraryFamily(
        collections.FIELDS,
        collections.clauses,
        collections.condition,
        collections.RULE_FIELDS,
        collections.FACETS,
    ),
    'capture': LibraryFamily(
        capture.FIELDS, capture.clauses, capture.condition, capture.RULE_FIELDS, capture.FACETS
    ),
    'location': LibraryFamily(
        location.FIELDS, location.clauses, location.condition, location.RULE_FIELDS
    ),
    'objects': LibraryFamily(
        objects.FIELDS, objects.clauses, objects.condition, objects.RULE_FIELDS, objects.FACETS
    ),
    'media': LibraryFamily(media.FIELDS, media.clauses, media.condition, media.RULE_FIELDS),
    'media_kind': LibraryFamily(
        media_kind.FIELDS, media_kind.clauses, media_kind.condition, media_kind.RULE_FIELDS
    ),
    'place': LibraryFamily(
        place.FIELDS, place.clauses, place.condition, place.RULE_FIELDS, place.FACETS
    ),
    'text': LibraryFamily(text.FIELDS, text.clauses, text.condition, text.RULE_FIELDS),
    'people': LibraryFamily(
        people.FIELDS, people.clauses, people.condition, people.RULE_FIELDS, people.FACETS
    ),
    'events': LibraryFamily(events.FIELDS, events.clauses, events.condition, events.RULE_FIELDS),
    'stacks': LibraryFamily(stacks.FIELDS, stacks.clauses, stacks.condition, stacks.RULE_FIELDS),
    'quality': LibraryFamily(
        quality.FIELDS, quality.clauses, quality.condition, quality.RULE_FIELDS
    ),
    'expressions': LibraryFamily(
        expressions.FIELDS, expressions.clauses, expressions.condition, expressions.RULE_FIELDS
    ),
    'calendar': LibraryFamily(
        calendar.FIELDS, calendar.clauses, calendar.condition, calendar.RULE_FIELDS
    ),
    'folders': LibraryFamily(
        folders.FIELDS, folders.clauses, folders.condition, folders.RULE_FIELDS
    ),
    'size': LibraryFamily(size.FIELDS, size.clauses, size.condition, size.RULE_FIELDS),
    'colour': LibraryFamily(colour.FIELDS, colour.clauses, colour.condition, colour.RULE_FIELDS),
    'utility': LibraryFamily(
        utility.FIELDS, utility.clauses, utility.condition, utility.RULE_FIELDS
    ),
    'plate_text': LibraryFamily(
        plate_text.FIELDS,
        plate_text.clauses,
        plate_text.condition,
        plate_text.RULE_FIELDS,
    ),
}

# filter fields the registry answers itself: a smart album inlines its stored rule, compiled
# through every family (one level: no rule field names a smart album), and ``rule`` is a rule
# the request carries as JSON
REGISTRY_FIELDS = frozenset({'smart_album', 'rule'})

# the one rule field no family answers: a saved search's meaning search is ranked by the search route
# and never compiled (a stored rule that holds one is refused by every reader that would compile it)
REGISTRY_RULE_FIELDS = (
    RuleFieldSpecRow(
        MEANING_FIELD, 'Looks like', 'text', (MEANING_MATCHES, MEANING_LIKE), semantic=True
    ),
)

# family -> the filter fields it will answer; the lane named beside each fills it and deletes its
# entry in the commit that compiles the field (a read-only table: a family never changes at run time).
PENDING: Mapping[str, tuple[str, ...]] = MappingProxyType({})


# facet -> the pending family that will serve it (its filter refuses the same way)
FACET_PENDING: Mapping[str, str] = MappingProxyType({})


def facet_fields() -> dict[str, FacetSpec]:
    """Every served facet by name, in the families' order."""
    return {name: spec for fam in FAMILIES.values() for name, spec in fam.facets.items()}


def refuse_pending_facets(names: Sequence[str]) -> None:
    """Raise :class:`FilterNotMovedError` when ``names`` holds a facet of a pending family."""
    for name in names:
        if name in FACET_PENDING:
            raise FilterNotMovedError(FACET_PENDING[name], (name,))


def facet_sql(name: str, where: Sequence[str], *, limit_param: str) -> str:
    """The values of the facet ``name`` over the photos ``where`` keeps with their photo counts,
    most photos first, ties by value, at most ``:limit_param`` rows: ``(value, label, n, values_total)``,
    where ``values_total`` is how many distinct values the field has before the limit cuts the list.

    Raises:
        FilterNotMovedError: a pending facet (400).
        ValueError: a facet no family serves.
    """
    refuse_pending_facets([name])
    spec = facet_fields().get(name)
    if spec is None:
        msg = f'fields: {name!r} is not a facet'
        raise ValueError(msg)
    counted = 'count(DISTINCT s.photo_key)' if spec.distinct else 'count(*)'
    joins = f' {spec.joins}' if spec.joins else ''
    return (
        f'SELECT {spec.value} AS value, {spec.label} AS label, {counted} AS n, count(*) OVER () AS values_total '  # nosec B608  constant fragments; values are bound
        f'FROM photo_state s{joins} WHERE {" AND ".join([*where, spec.test])} '
        f'GROUP BY 1, 2 ORDER BY n DESC, value LIMIT :{limit_param}'
    )


@dataclass(frozen=True)
class Order:
    """A library order: its keyset sort and the index that serves it. ``join`` is the join term of
    an order over another table: it names the key it lists by in braces (``{album}`` the bound album
    key, ``{colour}`` the bound colour index; ``key`` says which) and is also the membership test,
    so a list in that order holds exactly the photos of that album or colour."""

    sort: SortSpec
    index: str
    join: str | None = None
    key: Literal['album', 'colour'] | None = None


#: The type each key an order lists by is bound with.
ORDER_KEY_CASTS: Mapping[str, str] = MappingProxyType({'album': 'bigint', 'colour': 'smallint'})


ALBUM_MEMBERS_JOIN = (
    "JOIN membership_state m ON m.entity_key = {album} AND m.subject_kind = 'photo' "
    'AND m.subject_key = s.photo_key AND m.project_id = s.project_id'
)

COLOUR_MEMBERS_JOIN = (
    'JOIN photo_colours pc ON pc.project_id = s.project_id AND pc.photo_key = s.photo_key '
    'AND pc.colour = {colour}'
)

_TAKEN = SortKey('s.taken_local', 'timestamp', 'desc', nullable=True)
ORDERS: dict[str, Order] = {
    # two segments: dated (v), then undated (n)
    'taken': Order(
        sort_spec('taken', [_TAKEN], tiebreak='s.photo_key', tiebreak_kind='bigint'),
        'ix_photo_state_taken',
    ),
    'added': Order(
        sort_spec('added', [], tiebreak='s.photo_key', tiebreak_kind='bigint', direction='desc'),
        'ix_photo_state_added',
    ),
    # lane L-A1's trash list, newest trashed first
    'trashed': Order(
        sort_spec(
            'trashed',
            [SortKey('s.trashed_at', 'timestamptz', 'desc')],
            tiebreak='s.photo_key',
            tiebreak_kind='bigint',
        ),
        'ix_photo_state_trashed',
    ),
    # lane L-A5: an album's "oldest first", the timeline index read backwards (its missing times
    # first, as the planner matches them)
    'taken_asc': Order(
        sort_spec(
            'taken_asc',
            [SortKey('s.taken_local', 'timestamp', 'asc', nullable=True, nulls_first=True)],
            tiebreak='s.photo_key',
            tiebreak_kind='bigint',
        ),
        'ix_photo_state_taken',
    ),
    # lane L-A5: an album's photos in the person's order; a member without a position comes last
    'album_position': Order(
        sort_spec(
            'album_position',
            [SortKey('m.position', 'double', 'asc', nullable=True)],
            tiebreak='m.subject_key',
            tiebreak_kind='bigint',
        ),
        'ix_membership_state_position',
        ALBUM_MEMBERS_JOIN,
        'album',
    ),
    # one colour's photos, strongest first; a photo without the colour is not listed
    'colour': Order(
        sort_spec(
            'colour',
            [SortKey('pc.strength', 'real', 'desc')],
            tiebreak='pc.photo_key',
            tiebreak_kind='bigint',
        ),
        'ix_photo_colours_strength',
        COLOUR_MEMBERS_JOIN,
        'colour',
    ),
}


def known_fields() -> frozenset[str]:
    """Every filter field a family answers or a pending entry names."""
    answered = [f.fields for f in FAMILIES.values()]
    pending = [frozenset(fields) for fields in PENDING.values()]
    return frozenset().union(REGISTRY_FIELDS, *answered, *pending)


def refuse_pending(set_names: frozenset[str]) -> None:
    """Raise :class:`FilterNotMovedError` when ``set_names`` holds a field of a pending family;
    callers run it before they open a transaction."""
    for family, fields in PENDING.items():
        used = tuple(name for name in fields if name in set_names)
        if used:
            raise FilterNotMovedError(family, used)


def family_of_rule_field(field: str) -> LibraryFamily | None:
    """The family that serves the rule field ``field``, or ``None``."""
    return next(
        (fam for fam in FAMILIES.values() if any(r.field == field for r in fam.rule_fields)), None
    )


def rule_fields() -> dict[str, RuleFieldSpecRow]:
    """Every served rule field by name, in the families' order: the schema the rule validator and
    ``GET {L}/rules/schema`` read."""
    return {
        row.field: row
        for row in (
            *(r for fam in FAMILIES.values() for r in fam.rule_fields),
            *REGISTRY_RULE_FIELDS,
        )
    }


def _rule_item(item: Mapping[str, Any], scope: FilterScope, b: Binder) -> str:
    if 'group' in item:
        return compile_rule(item['group'], scope, b)
    field, op, value = item['field'], item['op'], item['value']
    if is_forgotten(field, value):
        return 'FALSE'
    if field == MEANING_FIELD:
        msg = f'{field}: a meaning search is read by the search route only'
        raise ValueError(msg)
    family = family_of_rule_field(field)
    if family is None:
        msg = f'{field}: no family serves this rule field'
        raise ValueError(msg)
    return family.condition(field, op, value, scope, b)


def compile_rule(rule: Mapping[str, Any], scope: FilterScope, b: Binder) -> str:
    """One null-free boolean over ``photo_state s`` for a valid ``library_rule/1``: ``all`` joins its
    entries with AND, ``any`` with OR, ``none`` is ``NOT`` of their OR. Each condition is its family's
    ``condition`` (the SQL a filter field runs); a person condition naming only a forgotten person is
    ``FALSE`` before any family is asked.

    Raises:
        ValueError: a field no family serves or a malformed value (a stored rule the schema no longer
            accepts fails closed).
    """
    inner = negated(scope) if rule['match'] == 'none' else scope
    parts = [_rule_item(item, inner, b) for item in rule['rules']]
    if rule['match'] == 'all':
        return '(' + ' AND '.join(parts) + ')'
    joined = '(' + ' OR '.join(parts) + ')'
    return joined if rule['match'] == 'any' else f'NOT {joined}'


def filter_rule(text: str) -> dict[str, Any]:
    """The rule a ``rule`` filter term holds: parsed and checked against the served fields with a smart
    album's limits and refusals (depth, size, no meaning search).

    Raises:
        RuleError: the first fault of the rule, with its JSON path (a ``ValueError``).
        ValueError: ``text`` is not a JSON object.
    """
    try:
        rule: dict[str, Any] = json.loads(text)
    except ValueError as exc:
        msg = f'rule: not JSON ({exc})'
        raise ValueError(msg) from exc
    validate_rule(rule, rule_fields(), kind='smart_album')
    return rule


def filter_conjuncts(f: LibraryFilterSpec, scope: FilterScope, b: Binder) -> list[str]:
    """The project, the visibility list and the families' conjuncts of ``f`` over ``photo_state s``.

    Raises:
        FilterNotMovedError: a pending field is set.
        ValueError: a malformed value (a date, an id), named by its field.
    """
    refuse_pending(set_fields(f))
    if scope.project_id is None:
        msg = 'a library list needs the bound project'
        raise ValueError(msg)
    parts = [
        f's.project_id = {b.bind(scope.project_id, cast="uuid")}',
        visibility.visibility_clause(f.visibility),
    ]
    for family in FAMILIES.values():
        parts.extend(family.clauses(f, scope, b))
    if f.smart_album is not None:
        parts.append(smart_album_clause(f.smart_album, scope, b))
    if f.rule is not None:
        parts.append(compile_rule(filter_rule(f.rule), scope, b))
    return parts


def smart_album_clause(smart_album_id: str, scope: FilterScope, b: Binder) -> str:
    """The photos the stored rule of ``smart_album_id`` keeps (an unknown smart album keeps none);
    the rule was read into ``scope`` for this request.

    Raises:
        ValueError: the smart album was not resolved for this request, or its rule no longer
            compiles.
    """
    rules = scope.smart_album_rules if isinstance(scope, LibraryScope) else {}
    if smart_album_id not in rules:
        msg = f'smart_album: {smart_album_id!r} was not resolved for this request'
        raise ValueError(msg)
    rule = rules[smart_album_id]
    if rule is None:
        return 'FALSE'
    if holds_meaning(rule):
        raise ValueError(SAVED_SEARCH_SENTENCE)
    album = scope.calendar_albums.get(smart_album_id) if isinstance(scope, LibraryScope) else None
    if album is None:
        return compile_rule(rule, scope, b)
    return _calendar_album_clause(rule, album, scope, b)


def _calendar_album_clause(
    rule: Mapping[str, Any], album: CalendarAlbumScope, scope: FilterScope, b: Binder
) -> str:
    """The test of an album of a calendar entry, a created output: the rules that keep a person out of
    anything the library makes (``block`` and ``hide``, and the face test that fails closed) apply to
    every photo; the utility test applies to the photos the rule matched and to the photos matching pinned
    (a machine decision), so only a photo the person added is in when it is a screenshot; a photo the person
    took out is out. No quality or stack test: an album keeps every shot. With ``album.candidates``
    the test is the complement inside the rule: what the album could take (a utility photo, or one
    the person took out)."""
    matched = compile_rule(rule, scope, b)
    added, pinned, removed = (
        ('FALSE', 'FALSE', 'FALSE')
        if album.album_key is None
        else (
            collections.album_override(album.album_key, 'added', b),
            collections.album_override(album.album_key, 'pinned', b),
            collections.album_override(album.album_key, 'removed', b),
        )
    )
    kept = ' AND '.join([f'({matched} OR {pinned})', *utility_clause(album.meanings_on)])
    created = created_clauses(rules_of(scope), ExclusionSql(scope, b))
    if album.candidates:
        return (
            '('
            + ' AND '.join([*created, matched, f'(NOT (({kept}) OR {added}) OR {removed})'])
            + ')'
        )
    return (
        '('
        + ' AND '.join(
            [
                *_album_reach(rule, album, scope, b),
                *created,
                f'(({kept}) OR {added})',
                f'NOT {removed}',
            ]
        )
        + ')'
    )


def _album_reach(
    rule: Mapping[str, Any], album: CalendarAlbumScope, scope: FilterScope, b: Binder
) -> list[str]:
    """The conjunct that bounds an album's photos for the planner, or none when its rule does not bound them.

    ``((matched OR pinned) AND ...) OR added`` holds an OR with a probe in it, so the planner takes no range
    of ``ix_photo_state_taken`` from it and a count (no ORDER BY) reads every photo of the library through
    the created-output tests: on a 4,877-photo library one album took about 60 ms and a page of more than 4
    ran over the page budget. Every photo that test keeps is in the window or is one the album holds as
    ``added`` or ``pinned``, so a test that says so, ahead of the others, changes no row. The window is a
    range of ``ix_photo_state_taken``, the overrides an uncorrelated ``ARRAY`` of the album's primary key
    (the form of the ``in`` test of this family), and the planner joins both with a BitmapOr."""
    window = calendar.during_reach(rule, scope, b)
    if window is None:
        return []
    if album.album_key is None:
        return [window]
    held = (
        'SELECT o.photo_key FROM smart_album_overrides o '  # nosec B608  constant fragments; values are bound
        f'WHERE o.smart_album_key = {b.bind(album.album_key, cast="bigint")} '
        f'AND o.decision IN ({b.bind("added")}, {b.bind("pinned")})'
    )
    return [f'({window} OR s.photo_key = ANY(ARRAY({held})))']


def _count_and_cover(cond: str, sort: SortSpec, cap_param: str, less: str | None) -> str:
    """``(count) AS n, cover AS cover`` of one album whose test is ``cond``: the count to ``:cap_param`` rows, and the
    first photo in the taken order (dated first, then undated), each probe a walk of the timeline index. When
    ``less`` is a test (the photos a show-less rule covers) the cover is the first photo it does not cover, and the
    first photo of all only when it covers every one."""
    counted = (
        f'(SELECT count(*) FROM (SELECT 1 FROM photo_state s WHERE {cond} LIMIT :{cap_param}) t)'  # nosec B608  constant fragments; values are bound
    )
    conds = [f'{cond} AND NOT {less}'] if less else []
    covers = [
        '(SELECT s.photo_key FROM photo_state s JOIN photos p ON p.photo_key = s.photo_key '  # nosec B608  constant fragments; values are bound
        f'WHERE {picked} AND {keyset_clause(sort, None, seg).sql} '
        f'ORDER BY {index_order(sort)} LIMIT 1)'
        for picked in [*conds, cond]
        for seg in ('v', 'n')
    ]
    return f'{counted} AS n, COALESCE({", ".join(covers)}) AS cover'


def smart_album_page_sql(
    branches: Sequence[Sequence[str]],
    sort: SortSpec,
    *,
    cap_param: str,
    lessened: Sequence[str | None] = (),
    rows: Sequence[int] = (),
) -> str:
    """The count (to ``:cap_param`` rows) and the cover photo key of each smart album of a page in
    ONE statement: a ``UNION ALL`` of one row ``(i, n, cover)`` per album (its conjuncts ``branches[i]``), see
    :func:`_count_and_cover`; ``i`` is ``rows[i]``, the album's place on the page (``i`` itself when ``rows`` is
    empty). ``lessened[i]``, when it is a test, names the photos a show-less rule covers."""
    rows_sql = [
        f'SELECT {rows[i] if rows else i} AS i, '
        + _count_and_cover(
            ' AND '.join(where), sort, cap_param, lessened[i] if i < len(lessened) else None
        )
        for i, where in enumerate(branches)
    ]
    return ' UNION ALL '.join(rows_sql)


PAGE_ALBUM = 'a'
"""The alias of the page of calendar albums that :func:`calendar_page_sql` walks: its columns ``i`` (the row of the
page), ``lo`` and ``hi`` (the window) and ``album_key``."""


def calendar_page_test(album: CalendarAlbumScope, scope: FilterScope, b: Binder) -> list[str]:
    """The test of an album of a calendar entry whose rule is one ``during`` (:func:`calendar.single_window`),
    over the columns of :data:`PAGE_ALBUM` instead of bound values: the conjuncts of
    :func:`_calendar_album_clause` for a page of such albums that one statement plans once. ``album`` gives
    only ``meanings_on``."""
    a = PAGE_ALBUM
    window = f'(s.taken_local IS NOT NULL AND (s.taken_local >= {a}.lo AND s.taken_local < {a}.hi))'
    key = f'{a}.album_key'
    added, pinned, removed = (
        collections.album_override_of(key, decision, b)
        for decision in ('added', 'pinned', 'removed')
    )
    kept = ' AND '.join([f'({window} OR {pinned})', *utility_clause(album.meanings_on)])
    held = (
        'SELECT o.photo_key FROM smart_album_overrides o '  # nosec B608  constant fragments; values are bound
        f'WHERE o.smart_album_key = {key} '
        f'AND o.decision IN ({b.bind("added")}, {b.bind("pinned")})'
    )
    created = created_clauses(rules_of(scope), ExclusionSql(scope, b))
    return [
        f'({window} OR s.photo_key = ANY(ARRAY({held})))',
        *created,
        f'(({kept}) OR {added})',
        f'NOT {removed}',
    ]


def calendar_page_sql(
    base: Sequence[str],
    test: Sequence[str],
    sort: SortSpec,
    *,
    cap_param: str,
    less: str | None,
) -> str:
    """The count and the cover of every calendar album of a page, as :func:`smart_album_page_sql` answers them
    (rows ``(i, n, cover)``), from ONE correlated statement: the albums are the arrays ``:cal_idx``, ``:cal_lo``,
    ``:cal_hi`` and ``:cal_key`` (the row of the page, the window, the key of the overrides), and the album's test
    ``test`` (:func:`calendar_page_test`) is written once after ``base`` (the project and the visibility list).
    Written once, the statement is planned once, where a ``UNION ALL`` of one arm per album repeats the whole
    created-output test in every arm and its planning alone took about 190 ms for 25 albums."""
    cond = ' AND '.join([*base, *test])
    return (
        f'SELECT {PAGE_ALBUM}.i, c.n, c.cover FROM unnest(CAST(:cal_idx AS integer[]), '
        'CAST(:cal_lo AS timestamp[]), CAST(:cal_hi AS timestamp[]), CAST(:cal_key AS bigint[])) '
        f'AS {PAGE_ALBUM}(i, lo, hi, album_key) '
        f'CROSS JOIN LATERAL (SELECT {_count_and_cover(cond, sort, cap_param, less)}) c'  # nosec B608  constant fragments; values are bound
    )


def index_order(sort: SortSpec, *, reverse: bool = False) -> str:
    """The ORDER BY of ``sort``, the same in both segments, with the nullable key's ``NULLS LAST``
    (``NULLS FIRST`` read backwards) written out. The planner matches an ORDER BY to an index only when its NULLS ordering
    equals the index column's (https://www.postgresql.org/docs/18/indexes-ordering.html), and every
    library index on a nullable key stores its missing rows last (``ix_photo_state_taken``:
    ``taken_local DESC NULLS LAST``): a bare ``DESC`` means ``NULLS FIRST`` and would sort the whole
    list. The key stays in the ORDER BY of the ``n`` segment too: ``taken_local IS NULL`` is not an
    equality to the planner, so without the key the index order is not recognised and every missing
    row of the project is read and sorted."""
    terms = order_terms(sort, 'v', reverse=reverse).split(', ')
    nullable = sort.nullable_index
    if nullable is not None:
        first = sort.keys[nullable].nulls_first != reverse
        terms[nullable] += ' NULLS FIRST' if first else ' NULLS LAST'
    return ', '.join(terms)


def page_sql(where: Sequence[str], sort: SortSpec, *, limit_param: str, joins: str = '') -> str:
    """One segment of a page (``where`` holds the segment's test): the keys of up to ``:limit_param``
    photos in the order of ``sort``, with the sort's columns ``k0..`` so the last row mints the next
    cursor. ``joins`` is the order's join term (:attr:`Order.join`, bound)."""
    joined = f' {joins}' if joins else ''
    return (
        f'SELECT s.photo_key, {sort.select_list()} FROM photo_state s{joined} '  # nosec B608  constant fragments; values are bound
        f'WHERE {" AND ".join(where)} ORDER BY {index_order(sort)} LIMIT :{limit_param}'
    )


def row_sql(
    where: Sequence[str],
    sort: SortSpec,
    *,
    reverse: bool,
    ordered: bool = True,
    limit_param: str | None = None,
    joins: str = '',
) -> str:
    """The photos of ``where`` (through the order's ``joins``) with the sort's columns ``k0..``: the first ``:limit_param`` of
    the segment ``where`` names in the order of ``sort`` (``reverse``: read backwards, the rows right before
    another, nearest first), one when no parameter is named, or, when not ``ordered``, the one row
    ``where`` names (a photo by its key)."""
    order = f' ORDER BY {index_order(sort, reverse=reverse)}' if ordered else ''
    limit = '1' if limit_param is None else f':{limit_param}'
    joined = f' {joins}' if joins else ''
    return (
        f'SELECT s.photo_key, {sort.select_list()} FROM photo_state s{joined} '  # nosec B608  constant fragments; values are bound
        f'WHERE {" AND ".join(where)}{order} LIMIT {limit}'
    )


def capped_count_sql(where: Sequence[str], *, cap_param: str, joins: str = '') -> str:
    """How many photos ``where`` keeps (through the order's ``joins``), stopping at ``:cap_param``
    rows."""
    joined = f' {joins}' if joins else ''
    inner = f'SELECT 1 FROM photo_state s{joined} WHERE {" AND ".join(where)} LIMIT :{cap_param}'  # nosec B608  constant fragments; values are bound
    return f'SELECT count(*) FROM ({inner}) t'  # nosec B608  constant fragments


def exact_count_sql(where: Sequence[str]) -> str:
    """How many photos ``where`` keeps, every one counted (a caller that asked for no cap)."""
    return f'SELECT count(*) FROM photo_state s WHERE {" AND ".join(where)}'  # nosec B608  constant fragments; values are bound


def summary_count_sql(vis_param: str, bucket_tests: Sequence[str]) -> str:
    """The photos of the visibility values ``:vis_param`` from ``sum_timeline_now`` (exact), in the
    summary buckets ``bucket_tests`` (conjuncts over its ``bucket`` column; none: all)."""
    where = ['project_id = :sum_project', f'vis = ANY(:{vis_param})', *bucket_tests]
    return f'SELECT COALESCE(sum(n), 0) FROM sum_timeline_now WHERE {" AND ".join(where)}'  # nosec B608  constant fragments; values are bound


def summary_buckets_sql(vis_param: str) -> str:
    """The non-empty summary buckets (months; the no-date bucket ``0001-01-01``) of the visibility
    values ``:vis_param`` from ``sum_timeline_now``, with their exact counts."""
    return (
        'SELECT bucket, sum(n)::bigint AS n FROM sum_timeline_now '  # nosec B608  constant fragments; values are bound
        f'WHERE project_id = :sum_project AND vis = ANY(:{vis_param}) GROUP BY bucket HAVING sum(n) > 0'
    )


__all__ = [
    'ALBUM_MEMBERS_JOIN',
    'FACET_PENDING',
    'FAMILIES',
    'ORDERS',
    'ORDER_KEY_CASTS',
    'PENDING',
    'REGISTRY_FIELDS',
    'REGISTRY_RULE_FIELDS',
    'FilterNotMovedError',
    'LibraryFamily',
    'LibraryScope',
    'Order',
    'capped_count_sql',
    'compile_rule',
    'exact_count_sql',
    'facet_fields',
    'facet_sql',
    'family_of_rule_field',
    'filter_conjuncts',
    'filter_rule',
    'index_order',
    'known_fields',
    'page_sql',
    'refuse_pending',
    'refuse_pending_facets',
    'row_sql',
    'rule_fields',
    'smart_album_clause',
    'smart_album_page_sql',
    'summary_buckets_sql',
    'summary_count_sql',
]
