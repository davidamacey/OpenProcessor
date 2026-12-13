"""The one builder of every library list, its count and the selection every bulk act resolves.

:func:`build` composes the statement of a list over ``photo_state s`` from the families of
:mod:`src.db.queries.library_filter`, in this order: the project and visibility list, the filter's
families, the view clauses of the library's exclusion rules
(:func:`~src.domain.library_visibility.view_clauses`), the bucket narrowing, then the keyset cursor of
the page. :func:`page_keys` reads a page of photo keys, :func:`count` states its total by the totals
rule (exact from ``sum_timeline_now`` when the filter is a visibility list only, less the photos a
view of hide rules takes out of it (:func:`hidden_of`), else counted to
``TOTAL_CAP`` inside ``COUNT_BUDGET_MS``), and :func:`resolve_selection` turns a
``LibrarySelection`` (named photos, a filter with its buckets, or both at once) into ascending chunks
of photo keys for one operation. Every ``{L}`` list route calls :func:`build` through these.

Keyset paging follows the row-comparison rule of
https://www.postgresql.org/docs/18/functions-comparisons.html#ROW-WISE-COMPARISON as
:mod:`src.db.queries.keyset` writes it; a page never uses ``OFFSET``.
"""

from __future__ import annotations

import dataclasses
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from sqlalchemy import text

from src.db.queries.item_filter.scope import Binder, FilterScope
from src.db.queries.keyset import keyset_clause
from src.db.queries.library_filter import (
    ORDER_KEY_CASTS,
    ORDERS,
    LibraryScope,
    capped_count_sql,
    compile_rule,
    exact_count_sql,
    filter_conjuncts,
    page_sql,
    summary_count_sql,
)
from src.db.queries.library_filter.exclusions import (
    ENABLED_RULES_SQL,
    ExclusionSql,
    active_rule,
    hidden_count_sql,
    hidden_keys_sql,
    rules_of,
)
from src.db.queries.library_filter.meanings import meaning_clause
from src.db.queries.library_filter.objects import CalendarAlbumScope
from src.db.queries.library_filter.people import canonical_person_id
from src.db.queries.library_filter.time import buckets_clause
from src.db.queries.library_filter.visibility import summary_vis
from src.db.queries.totals import scalar_in_budget
from src.db.repos import (
    calendar_albums as calendar_albums_repo,
    library_people_reads,
    library_points as points_repo,
    library_smart_albums as smart_album_repo,
    near_dup as near_dup_repo,
    settings as settings_repo,
)
from src.db.repos.item_reads import class_names_of, resolve_scope
from src.db.repos.photos import photo_keys_by_image_id
from src.domain.calendar_albums import album_window, during_entries
from src.domain.item_filter import ItemFilter
from src.domain.library_filter import (
    UNDATED,
    UNDATED_BUCKET,
    LibraryFilterSpec,
    parse_bucket,
    set_fields,
)
from src.domain.library_rules import FORGOTTEN, values_of
from src.domain.library_visibility import PLACE_RULE, has_view, view_clauses
from src.domain.list_totals import COUNT_BUDGET_MS, TOTAL_CAP, Total
from src.domain.location_policy import DEFAULT_LOCATION_POLICY
from src.domain.place_keys import parse_point_key
from src.domain.region_text import TextMatch
from src.domain.wire_ids import WireIdError, parse_dashed, to_uuid
from src.services.curation.list_cursor import (
    CursorError,
    cursor_carry,
    cursor_for_row,
    decode_cursor,
    decode_cursor_state,
    encode_cursor,
    split_rows,
)
from src.services.library import (
    culling_profile,
    expressions_access,
    plate_text_filter,
    settings as library_settings,
)
from src.services.library.meanings import document as meanings_document, status as meanings_status
from src.services.rejections import rejection


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterable, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.keyset import Segment, SortSpec
    from src.domain.library_filter import BucketRange
    from src.schemas.curation.library_organise import LibraryFilter, LibrarySelection

SELECTION_CHUNK = 1_000
"""Photo keys in one chunk of a resolved selection: what a bulk act writes in one transaction."""
_IDS_SORT = 'selection_ids'
_TUPLE_FIELDS = (
    'class_name', 'place', 'geo_bbox', 'camera_model', 'lens_model', 'keyword', 'person',
    'person_any', 'event', 'trip', 'colour',
)  # fmt: skip


@dataclass(frozen=True)
class Also:
    """The conjuncts of another rule over ``photo_state s`` (a share's :class:`Eligibility`-style rule) and
    their bound values; :func:`build` appends them after the view clauses."""

    where: tuple[str, ...]
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ListSpec:
    """What one list reads: its filter, its order (a key of ``ORDERS``), the timeline buckets it is
    narrowed to (``None``: all), the largest photo key it may hold (``None``: no bound) and a valid
    ``library_rule/1`` it also applies (an unsaved rule's preview, a smart album's own rule)."""

    filter: LibraryFilterSpec
    order: str = 'taken'
    buckets: tuple[BucketRange, ...] | None = None
    max_key: int | None = None
    rule: Mapping[str, Any] | None = None
    order_key: int | None = None
    """The key an order with a join term lists by: the album's key for ``album_position``, the colour's
    index for ``colour``. That order needs it, any other refuses it."""
    meaning_key: int | None = None
    """The key of a meaning: the list keeps only its stored matches, inside the filter and the
    views."""
    also: Also | None = None
    """Conjuncts a photo must pass besides the filter and the views (the share rule). A list with
    ``also`` is never counted from the summary."""


@dataclass(frozen=True)
class BuiltList:
    """A list composed by :func:`build`: its conjuncts over ``photo_state s`` (without the cursor),
    their bound values, its sort and the segments it reads, in order (``v`` dated then ``n`` undated
    for the taken order; one ``v`` for every other order)."""

    where: tuple[str, ...]
    params: Mapping[str, Any]
    sort: SortSpec
    segments: tuple[Segment, ...]
    joins: str = ''
    """The join term of the order (bound), empty for an order over ``photo_state`` alone."""

    def statement(
        self, seg: Segment, after: Sequence[Any] | None, limit: int
    ) -> tuple[str, dict[str, Any]]:
        """One segment of a page after the row holding ``after`` (``None``: from the start)."""
        keyset = keyset_clause(self.sort, after, seg)
        where = [*self.where, *([keyset.sql] if keyset.sql else [])]
        params = {**self.params, **keyset.params, 'lim': limit}
        return page_sql(where, self.sort, limit_param='lim', joins=self.joins), params


@dataclass(frozen=True)
class Page:
    """The photo keys of one page in list order and the cursor of the next (``None``: the end)."""

    photo_keys: list[int]
    next_cursor: str | None


@dataclass(frozen=True)
class SelectionChunk:
    """At most :data:`SELECTION_CHUNK` photo keys of a selection, ascending (the order every writer
    locks in); ``after`` resumes the walk right after this chunk (``None``: nothing follows).
    ``missing`` counts the named ids that are unknown or of another project (first chunk only)."""

    photo_keys: tuple[int, ...]
    after: str | None
    missing: int = 0


def spec_of(f: LibraryFilter) -> LibraryFilterSpec:
    """The domain form of a wire ``LibraryFilter`` (lists become tuples)."""
    data: dict[str, Any] = f.model_dump()
    for name in _TUPLE_FIELDS:
        if data[name] is not None:
            data[name] = tuple(data[name])
    return LibraryFilterSpec(**data)


def buckets_of(keys: Sequence[str] | None) -> tuple[BucketRange, ...] | None:
    """The ranges of timeline bucket keys (``undated`` included). Raises ``ValueError``."""
    return None if keys is None else tuple(parse_bucket(k) for k in keys)


async def library_scope(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    positions: bool = True,
    class_names: Sequence[str] = (),
    smart_albums: Sequence[str] = (),
    rules: Sequence[Mapping[str, Any]] = (),
    persons: Sequence[str] = (),
    points: Sequence[str] = (),
    typed_text: tuple[str, TextMatch] | None = None,
    reading_check: bool = False,
    expressions: bool = False,
) -> LibraryScope:
    """The scope of the bound library's statements: its id; when ``positions`` (a location field,
    a tile's badge), its ``location_policy``; the stored rule of each of ``smart_albums`` (one read
    for all; ``None`` for an id the library does not hold); and the family of each class name that
    ``class_names``, those stored rules and ``rules`` ask, resolved by the item filter's own rule
    (:func:`~src.db.repos.item_reads.resolve_scope`), one read per distinct name; and the live person of
    each id in ``persons``, those stored rules and ``rules`` (the end of its merge chain, in one read for
    all); and the library's enabled exclusion rules (one read), each person rule's person resolved in
    that same read of merge chains, each class rule's class with the others; its current image-level
    near-duplicate run (the stacks) and the blur limit of its culling profile (the quality filter); and
    whether the loaded places-of-interest set holds each landmark id of ``points`` and of the rules (one
    read; a filter that names a landmark the set lacks is refused, never read as another one); and the
    ``typed_text`` (a typed plate: its text and match) resolved into the folds or items it matches
    (:mod:`src.services.library.plate_readings_filter`; 400 for a refusal), and ``reading_check`` (the filter
    asks for the plates to check): refused while plate reading is off. ``expressions`` (the filter names
    ``eyes`` or ``smiling``): refused with 409 ``faces_off`` while faces are off or covered in the app.
    The location policy is
    also read whenever a rule names a place, so every surface applies a place rule under the policy
    the library really has (a box is widened as the policy rounds positions). The session is inside
    ``project_tx``."""
    if reading_check:
        await plate_text_filter.require_reading_on(session, project_id)
    if expressions:
        sentence = await expressions_access.refusal(session, project_id)
        if sentence is not None:
            raise rejection(409, 'faces_off', sentence)
    found = await session.execute(text(ENABLED_RULES_SQL), {'project': project_id})
    exclusion_rows = [dict(r) for r in found.mappings()]
    row = await settings_repo.get_settings(session, project_id)
    policy = None
    if positions or any(r['subject_kind'] == PLACE_RULE for r in exclusion_rows):
        policy = DEFAULT_LOCATION_POLICY if row is None else row.location_policy
    values = await library_settings.read_values(session, project_id)
    stored, calendar_rows = await _stored_rules(session, project_id, smart_albums)
    names = set(class_names)
    named_persons = set(persons)
    named_rules = [*rules, *(r for r in stored.values() if r is not None)]
    wanted_points = {uuid.UUID(p) for p in points} | {
        uuid.UUID(p) for p in points_in_rules(named_rules)
    }
    for rule in named_rules:
        names.update(values_of(rule, 'class_name'))
        named_persons.update(v for v in values_of(rule, 'person') if v != FORGOTTEN)
    for r in exclusion_rows:
        if r['subject_kind'] == 'class':
            names.add(r['subject']['class_name'])
        elif r['subject_kind'] == 'person' and r['entity_id'] is not None:
            named_persons.add(str(r['entity_id']))
    families: dict[str, tuple[int, ...]] = {}
    for name in sorted(names):
        resolved = await resolve_scope(session, project_id, ItemFilter(class_names=[name]))
        families[name] = resolved.class_family
    registry_names = await class_names_of(
        session, project_id, sorted({c for family in families.values() for c in family})
    )
    family_names = {
        name: tuple(sorted({registry_names[c] for c in family if c in registry_names}))
        for name, family in families.items()
    }
    person_keys = await _person_keys(session, project_id, sorted(named_persons))
    run = await near_dup_repo.current_run(session, project_id, 'image')
    held = await points_repo.loaded_ids(session, sorted(wanted_points))
    typed = (
        None
        if typed_text is None
        else await plate_text_filter.resolve(session, project_id, *typed_text)
    )
    return LibraryScope(
        location_policy=policy,
        project_id=project_id,
        class_families=families,
        class_family_names=family_names,
        smart_album_rules=stored,
        calendar_albums=await _calendar_albums(session, project_id, calendar_rows),
        person_keys=person_keys,
        loaded_points={str(p): p in held for p in wanted_points},
        exclusion_rules=tuple(active_rule(r, person_keys) for r in exclusion_rows),
        stack_run_id=None if run is None else run.id,
        reading_check=reading_check,
        expressions_served=expressions,
        blur_max=await culling_profile.blur_limit(session, project_id),
        hide_low_quality=values.hide_low_quality,
        today=library_settings.day_of(values),
        box_text=None if typed is None else typed.query,
        box_text_keys=None if typed is None else typed.item_keys,
    )


def _point_ids(values: Iterable[str]) -> set[uuid.UUID]:
    """The landmark ids among place keys; a malformed ``point:`` key is left out (the filter refuses it by name)."""
    found: set[uuid.UUID] = set()
    for value in values:
        try:
            point = parse_point_key(value)
        except ValueError:
            continue
        if point is not None:
            found.add(point)
    return found


def typed_text_of(f: LibraryFilter | LibraryFilterSpec) -> tuple[str, TextMatch] | None:
    """The typed plate a filter names and how it matches: what :func:`library_scope` resolves for it."""
    if f.plate_text is None:
        return None
    return f.plate_text, f.plate_text_match or 'exact'


def expressions_of(f: LibraryFilter | LibraryFilterSpec) -> bool:
    """Whether a filter names ``eyes`` or ``smiling``: what :func:`library_scope` refuses while faces are off."""
    return f.eyes is not None or f.smiling is not None


def points_of(f: LibraryFilter | LibraryFilterSpec) -> tuple[str, ...]:
    """The landmark ids (``point:<GERS id>``) a filter's ``place`` names: what :func:`library_scope` resolves."""
    return tuple(sorted(str(p) for p in _point_ids(f.place or ())))


def points_in_rules(rules: Iterable[Mapping[str, Any]]) -> list[str]:
    """The landmark ids the ``place`` conditions of valid ``rules`` name."""
    return sorted({str(p) for r in rules for p in _point_ids(values_of(r, 'place'))})


def persons_of(f: LibraryFilter | LibraryFilterSpec) -> tuple[str, ...]:
    """The person ids a filter names (``person`` and ``person_any``): what :func:`library_scope`
    resolves for it."""
    return (*(f.person or ()), *(f.person_any or ()))


async def _person_keys(
    session: AsyncSession, project_id: uuid.UUID, person_ids: Sequence[str]
) -> dict[str, int | None]:
    """The live person (``entity_key``) each person id stands for, by canonical wire id; ``None`` for
    an id no person holds. A malformed id is left out: the filter refuses it by name."""
    wanted: dict[uuid.UUID, str] = {}
    for given in person_ids:
        try:
            canonical = canonical_person_id(given)
        except ValueError:
            continue
        wanted[uuid.UUID(canonical)] = canonical
    if not wanted:
        return {}
    ends = await library_people_reads.person_end_keys(session, project_id, list(wanted))
    return {wanted[i]: end for i, end in ends.items()}


async def _stored_rules(
    session: AsyncSession, project_id: uuid.UUID, smart_albums: Sequence[str]
) -> tuple[dict[str, Mapping[str, Any] | None], dict[str, tuple[int, Mapping[str, Any]]]]:
    """The stored rule of each smart album id, read in one statement (a malformed id names none), and
    for the albums of kind ``calendar_album`` among them their key with their rule."""
    wanted = sorted(set(smart_albums))
    if not wanted:
        return {}, {}
    ids = [given for given in wanted if parse_dashed(given) is not None]
    found: dict[str, Mapping[str, Any] | None] = dict.fromkeys(wanted)
    calendar: dict[str, tuple[int, Mapping[str, Any]]] = {}
    if ids:
        for stored in await smart_album_repo.stored_rules(session, project_id, ids):
            found[str(stored.smart_album_id)] = stored.rule
            if stored.kind == 'calendar_album':
                calendar[str(stored.smart_album_id)] = (
                    int(stored.smart_album_key),
                    stored.rule,
                )
    return found, calendar


async def meanings_switch(session: AsyncSession, project_id: uuid.UUID) -> bool:
    """Whether the library's meanings are on, for a statement inside ``project_tx`` (what a created output
    passes to ``utility_clause``); the document is read first, on the config store's own connection."""
    loaded = await meanings_document.load_set()
    return (await meanings_status.current(session, project_id, loaded)).on


async def _calendar_albums(
    session: AsyncSession,
    project_id: uuid.UUID,
    albums: Mapping[str, tuple[int, Mapping[str, Any]]],
) -> dict[str, CalendarAlbumScope]:
    """What the test of each named calendar album needs: the window of every entry its rule follows (one
    read of the entries, ``= ANY``) and whether meanings are on (read once, and only when such an album is
    named). An entry that no longer exists has no window."""
    if not albums:
        return {}
    wanted = {e for _, rule in albums.values() for e in during_entries(rule)}
    times = await calendar_albums_repo.entry_times(
        session, project_id, [uuid.UUID(e) for e in sorted(wanted)]
    )
    windows = {str(t.calendar_event_id): w for t in times if (w := album_window(t)) is not None}
    on = await meanings_switch(session, project_id)
    return {
        given: CalendarAlbumScope(
            key, {e: windows[e] for e in during_entries(rule) if e in windows}, on
        )
        for given, (key, rule) in albums.items()
    }


def _segments(spec: ListSpec, sort: SortSpec) -> tuple[Segment, ...]:
    if sort.nullable_index is None:
        return ('v',)
    if spec.buckets is None:
        return ('v', 'n')
    undated = any(b.key == UNDATED for b in spec.buckets)
    dated = any(b.key != UNDATED for b in spec.buckets)
    return (*(('v',) if dated else ()), *(('n',) if undated else ()))


def build(scope: FilterScope, spec: ListSpec, *, prefix: str = 'flt') -> BuiltList:
    """The list ``spec`` over ``photo_state s``; its bound values are named ``<prefix><n>`` (a
    statement that joins several lists gives each its own prefix).

    Raises:
        FilterNotMovedError: a pending filter field is set (400).
        ValueError: an unknown order or a malformed value (400).
    """
    order = ORDERS.get(spec.order)
    if order is None:
        msg = f'order: {spec.order!r} is not one of {", ".join(ORDERS)}'
        raise ValueError(msg)
    if (order.join is None) != (spec.order_key is None):
        msg = (
            f'order {spec.order!r} lists one {order.key}: give order_key'
            if order.join is not None
            else f'order_key belongs to an order over an album or a color, not {spec.order!r}'
        )
        raise ValueError(msg)
    b = Binder(prefix=prefix)
    joins = ''
    if order.join is not None and order.key is not None:
        key = b.bind(spec.order_key, cast=ORDER_KEY_CASTS[order.key])
        joins = order.join.format(**{order.key: key})
    where = filter_conjuncts(spec.filter, scope, b)
    if spec.rule is not None:
        where.append(compile_rule(spec.rule, scope, b))
    where.extend(view_clauses(rules_of(scope), ExclusionSql(scope, b)))
    if spec.meaning_key is not None:
        where.append(meaning_clause(spec.meaning_key, b))
    if spec.buckets is not None:
        where.append(buckets_clause(spec.buckets, b))
    if spec.max_key is not None:
        where.append(f's.photo_key <= {b.bind(spec.max_key, cast="bigint")}')
    params = dict(b.params)
    if spec.also is not None:
        clash = params.keys() & spec.also.params.keys()
        if clash:
            msg = f'also: {sorted(clash)} are already bound by the list'
            raise ValueError(msg)
        where.extend(spec.also.where)
        params.update(spec.also.params)
    return BuiltList(tuple(where), params, order.sort, _segments(spec, order.sort), joins)


async def walk_rows(
    session: AsyncSession,
    built: BuiltList,
    state: tuple[Segment, Sequence[Any]] | None,
    limit: int,
) -> list[Mapping[str, Any]]:
    """Up to ``limit`` rows from the row after ``state`` (its segment and key values), crossing
    from the dated to the undated segment when the first runs out."""
    rows: list[Mapping[str, Any]] = []
    start = built.segments.index(state[0]) if state is not None else 0
    for i, seg in enumerate(built.segments[start:]):
        after = state[1] if state is not None and i == 0 else None
        sql, params = built.statement(seg, after, limit - len(rows))
        rows.extend(dict(r) for r in (await session.execute(text(sql), params)).mappings())
        if len(rows) >= limit:
            break
    return rows


async def page_keys(
    session: AsyncSession,
    scope: FilterScope,
    spec: ListSpec,
    *,
    cursor: str | None,
    limit: int,
    carry: dict[str, Any] | None = None,
) -> Page:
    """One page of ``spec``: at most ``limit`` photo keys after ``cursor`` and the next cursor
    (carrying ``carry``, the first page's totals).

    Raises:
        CursorError: the cursor is garbage or belongs to another order (400).
    """
    built = build(scope, spec)
    state = None
    if cursor is not None:
        decoded = decode_cursor_state(cursor, built.sort)
        if decoded.seg not in built.segments:
            msg = 'cursor segment is not one this list reads'
            raise CursorError(msg)
        state = (decoded.seg, decoded.after)
    rows = await walk_rows(session, built, state, limit + 1)
    kept, next_cursor = split_rows(rows, built.sort, limit, carry)
    return Page([int(r['photo_key']) for r in kept], next_cursor)


def _summary_buckets(buckets: Sequence[BucketRange] | None, b: Binder) -> list[str] | None:
    """The bucket narrowing as tests on ``sum_timeline.bucket``, or ``None`` when a bucket is finer
    than a month (the summary cannot count a day)."""
    if buckets is None:
        return []
    tests: list[str] = []
    for bucket in buckets:
        if bucket.granularity == 'day':
            return None
        if bucket.start is None or bucket.end is None:
            tests.append(f'bucket = {b.bind(UNDATED_BUCKET, cast="date")}')
        else:
            start, end = b.bind(bucket.start, cast='date'), b.bind(bucket.end, cast='date')
            tests.append(f'(bucket >= {start} AND bucket < {end})')
    return ['(' + ' OR '.join(tests) + ')'] if tests else ['FALSE']


def _listed_vis(spec: ListSpec) -> tuple[int, ...] | None:
    if (
        spec.max_key is not None
        or spec.rule is not None
        or spec.meaning_key is not None
        or spec.also is not None
        or set_fields(spec.filter) - {'visibility'}
    ):
        return None
    return summary_vis(spec.filter.visibility)


def summary_vis_of(scope: FilterScope, spec: ListSpec) -> tuple[int, ...] | None:
    """The ``sum_timeline`` visibility values that count ``spec`` exactly, or ``None`` when the
    summary cannot: a filter beyond the visibility list, a key bound, a meaning, a view (an enabled hide-level
    exclusion rule of ``scope``; :func:`hidden_of` then names what the summary counts too many), or
    ``favourites``."""
    return None if has_view(rules_of(scope)) else _listed_vis(spec)


@dataclass(frozen=True)
class HiddenList:
    """The photos of a summary list that a view takes out: the summary's visibility values, the keys
    the hide rules may cover (each rule kind through its own index) and the conjuncts over
    ``photo_state s`` that keep those of them the list holds and the view clauses leave out."""

    vis: tuple[int, ...]
    candidates: str
    where: tuple[str, ...]
    params: Mapping[str, Any]


def hidden_of(scope: FilterScope, spec: ListSpec) -> HiddenList | None:
    """What a view takes out of ``spec`` when ``spec`` is a list the summary counts once the view is
    set aside; ``None`` without a view or for any other list. The summary's count minus the count of
    these photos is the list's count, read at a cost that follows the photos the rules cover, never
    the library (``sum_timeline_now`` equals a ``GROUP BY`` of ``photo_state``)."""
    rules = rules_of(scope)
    vis = _listed_vis(spec)
    if vis is None or not has_view(rules) or not isinstance(scope, LibraryScope):
        return None
    listed = build(dataclasses.replace(scope, exclusion_rules=()), spec, prefix='hid')
    b = Binder(prefix='hidx')
    kept = view_clauses(rules, ExclusionSql(scope, b))
    candidates = hidden_keys_sql(rules, scope, b)
    where = (*listed.where, f'NOT ({" AND ".join(kept)})')
    return HiddenList(vis, candidates, where, {**listed.params, **b.params})


async def _summary_count(session: AsyncSession, scope: FilterScope, spec: ListSpec) -> Total | None:
    """The exact count from ``sum_timeline_now`` when ``spec`` is a visibility list only (and its
    buckets are months, years or ``undated``), less the photos a view takes out of it
    (:func:`hidden_of`, counted inside ``COUNT_BUDGET_MS``); else ``None``. A list in an order with a
    join term (an album, a colour) holds only the photos that join finds, which the summary does not
    know: it is counted."""
    if spec.order_key is not None:
        return None
    vis = summary_vis_of(scope, spec)
    hidden = None if vis is not None else hidden_of(scope, spec)
    if hidden is not None:
        vis = hidden.vis
    if vis is None:
        return None
    b = Binder(prefix='sum')
    tests = _summary_buckets(spec.buckets, b)
    if tests is None:
        return None
    params = {**b.params, 'sum_project': scope.project_id, 'sum_vis': list(vis)}
    n = int((await session.execute(text(summary_count_sql('sum_vis', tests)), params)).scalar_one())
    if hidden is None:
        return Total.exact(n)
    statement = text(hidden_count_sql(hidden.candidates, hidden.where))
    left_out = await scalar_in_budget(session, statement, dict(hidden.params), COUNT_BUDGET_MS)
    return None if left_out is None else Total.exact(n - int(left_out))


async def count(session: AsyncSession, scope: FilterScope, spec: ListSpec) -> Total:
    """The total of ``spec`` by the totals rule: exact from the summary when it can, else counted to
    ``TOTAL_CAP + 1`` rows inside ``COUNT_BUDGET_MS`` (``total_unknown`` when it ran over; a
    savepoint keeps the caller's transaction usable)."""
    exact = await _summary_count(session, scope, spec)
    if exact is not None:
        return exact
    built = build(scope, spec)
    statement = text(capped_count_sql(built.where, cap_param='cap_plus', joins=built.joins))
    n = await scalar_in_budget(
        session, statement, {**built.params, 'cap_plus': TOTAL_CAP + 1}, COUNT_BUDGET_MS
    )
    return Total.not_counted() if n is None else Total.of_count(int(n), TOTAL_CAP)


def carried_total(cursor: str | None, sort_id: str) -> Total | None:
    """The total the first page counted and ``cursor`` carries, ``None`` when this page has to count.

    Raises:
        CursorError: the cursor is garbage or belongs to another sort.
    """
    if cursor is None:
        return None
    carry = cursor_carry(cursor, sort_id=sort_id)
    if carry is None:
        return None
    return Total(int(carry['total']), bool(carry['total_capped']), bool(carry['total_unknown']))


async def selection_watermark(session: AsyncSession, project_id: uuid.UUID) -> int | None:
    """The largest photo key of the library now (``ix_photo_state_added``): what an act passes as
    ``watermark`` so a photo ingested after it started is never added to it when it resumes."""
    found = await session.execute(
        text('SELECT max(photo_key) FROM photo_state WHERE project_id = :project'),
        {'project': project_id},
    )
    value = found.scalar_one()
    return None if value is None else int(value)


LockedMode = Literal['out', 'with', 'list']
"""Which locked photos a selection reaches. ``out`` (every surface but the folder's own): a locked photo's id
names nothing and the filter never lists one. ``with``: a named locked photo is found, so an act on it can say
409 ``photo_locked`` and a move into the folder can leave it alone. ``list``: the folder's own selection, named
ids found and a filter read over the locked list (a move out)."""


async def _named_keys(
    session: AsyncSession,
    project_id: uuid.UUID,
    image_ids: Sequence[str] | None,
    locked: LockedMode = 'out',
) -> tuple[list[int], int]:
    """The ascending keys of the named photos of the project, whatever their visibility (a locked photo
    only as ``locked`` allows), in one statement (``uq_photos_image_id``), and how many distinct ids named no
    photo of it."""
    if not image_ids:
        return [], 0
    wanted = set(image_ids)
    well_formed = []
    for image_id in wanted:
        try:
            to_uuid(image_id)
        except WireIdError:
            continue
        well_formed.append(image_id)
    found = await photo_keys_by_image_id(
        session, project_id, well_formed, with_locked=locked != 'out'
    )
    return sorted(found.values()), len(wanted) - len(found)


def project_of(scope: FilterScope) -> uuid.UUID:
    """The bound project of ``scope``. Raises ``ValueError`` when the scope has none."""
    if scope.project_id is None:
        msg = 'a library read needs the bound project'
        raise ValueError(msg)
    return scope.project_id


def _filter_spec(
    selection: LibrarySelection, watermark: int | None, locked: LockedMode = 'out'
) -> ListSpec | None:
    if selection.filter is None:
        return None
    spec = spec_of(selection.filter)
    if locked == 'list':
        spec = dataclasses.replace(spec, visibility='locked')
    return ListSpec(spec, 'taken', buckets_of(selection.buckets), watermark)


def _resume_point(after: str | None, sort: SortSpec) -> tuple[int | None, Any]:
    """``(the last named key served, None)`` or ``(None, the filter cursor state)``."""
    if after is None:
        return None, None
    try:
        last = decode_cursor(after, sort_id=_IDS_SORT)
    except CursorError:
        decoded = decode_cursor_state(after, sort)
        return None, (decoded.seg, decoded.after)
    if len(last) != 1 or not isinstance(last[0], int) or isinstance(last[0], bool):
        msg = 'cursor is not one this selection served'
        raise CursorError(msg)
    return int(last[0]), None


async def resolve_selection(
    session: AsyncSession,
    scope: FilterScope,
    selection: LibrarySelection,
    *,
    watermark: int | None = None,
    after: str | None = None,
    locked: LockedMode = 'out',
) -> AsyncIterator[SelectionChunk]:
    """The photo keys of ``selection`` in chunks of at most :data:`SELECTION_CHUNK`, ascending
    (:func:`resolve_spec` of the wire selection's own parts).

    Raises:
        CursorError: ``after`` is not a cursor of this selection (400).
        FilterNotMovedError: the filter sets a pending field (400).
        ValueError: a malformed filter value or bucket (400).
    """
    async for chunk in resolve_spec(
        session,
        scope,
        selection.image_ids,
        _filter_spec(selection, watermark, locked),
        after=after,
        locked=locked,
    ):
        yield chunk


async def resolve_spec(
    session: AsyncSession,
    scope: FilterScope,
    image_ids: Sequence[str] | None,
    spec: ListSpec | None,
    *,
    after: str | None = None,
    locked: LockedMode = 'out',
) -> AsyncIterator[SelectionChunk]:
    """The photo keys of the named ``image_ids`` and of the list ``spec`` (either may be absent), in
    chunks of at most :data:`SELECTION_CHUNK`, ascending.

    The named ids come first, resolved in one statement whatever their visibility (the trash view
    restores named trashed photos); unknown ids and ids of another project are counted in the first
    chunk's ``missing``. The list part then walks :func:`build` in the taken order (its buckets,
    ``undated`` included, and its visibility applied), each chunk sorted ascending, leaving out keys
    the named part yielded. ``spec.max_key`` bounds it to the photos that existed when the act
    started; ``after`` (a chunk's ``after``) resumes the walk. A mixed selection is one call, so one
    operation. A caller whose filter is not the wire ``LibraryFilter`` (the metadata edits' media
    filter) builds the spec itself.

    Raises:
        CursorError: ``after`` is not a cursor of this selection (400).
        FilterNotMovedError: the filter sets a pending field (400).
        ValueError: a malformed filter value or bucket (400).
    """
    built = None if spec is None else build(scope, spec)
    taken_sort = ORDERS['taken'].sort
    last_named, state = _resume_point(after, taken_sort)
    named, missing = await _named_keys(session, project_of(scope), image_ids, locked)
    named_set = set(named)
    if state is None:
        rest = [k for k in named if last_named is None or k > last_named]
        if after is None and not rest and image_ids:
            yield SelectionChunk((), encode_cursor(_IDS_SORT, [0]) if built else None, missing)
            missing = 0
        for i in range(0, len(rest), SELECTION_CHUNK):
            chunk = rest[i : i + SELECTION_CHUNK]
            last = i + SELECTION_CHUNK >= len(rest)
            resume = None if last and built is None else encode_cursor(_IDS_SORT, [chunk[-1]])
            yield SelectionChunk(tuple(chunk), resume, missing)
            missing = 0
    if built is None:
        return
    while True:
        rows = await walk_rows(session, built, state, SELECTION_CHUNK + 1)
        page = rows[:SELECTION_CHUNK]
        more = len(rows) > SELECTION_CHUNK
        resume = cursor_for_row(built.sort, page[-1]) if more and page else None
        keys = sorted(int(r['photo_key']) for r in page if int(r['photo_key']) not in named_set)
        if keys or resume is None:
            yield SelectionChunk(tuple(keys), resume)
        if not more:
            return
        decoded = decode_cursor_state(resume, built.sort) if resume else None
        state = None if decoded is None else (decoded.seg, decoded.after)


async def count_selection(
    session: AsyncSession,
    scope: FilterScope,
    selection: LibrarySelection,
    *,
    cap: int | None = None,
    locked: LockedMode = 'out',
) -> Total:
    """How many photos ``selection`` names, the same set :func:`resolve_selection` yields: exact,
    or counted to ``cap`` (``capped`` when more match; lane L-A1 asks ``cap=201`` to choose the
    inline path or a job).

    Raises:
        FilterNotMovedError: the filter sets a pending field (400).
        ValueError: a malformed filter value or bucket (400).
    """
    return await count_spec(
        session,
        scope,
        selection.image_ids,
        _filter_spec(selection, None, locked),
        cap=cap,
        locked=locked,
    )


async def count_spec(
    session: AsyncSession,
    scope: FilterScope,
    image_ids: Sequence[str] | None,
    spec: ListSpec | None,
    *,
    cap: int | None = None,
    locked: LockedMode = 'out',
) -> Total:
    """:func:`count_selection` of the named ``image_ids`` and the list ``spec``, the same set
    :func:`resolve_spec` yields."""
    named, _missing = await _named_keys(session, project_of(scope), image_ids, locked)
    if cap is not None and len(named) > cap:
        return Total.of_count(len(named), cap)
    if spec is None:
        return Total.of_count(len(named), cap) if cap is not None else Total.exact(len(named))
    if not named:
        exact = await _summary_count(session, scope, spec)
        if exact is not None:
            return Total.of_count(exact.n, cap) if cap is not None else exact
    built = build(scope, spec)
    where = [*built.where, 'NOT (s.photo_key = ANY(:named))']
    params: dict[str, Any] = {**built.params, 'named': named}
    if cap is None:
        sql = exact_count_sql(where)
    else:
        sql = capped_count_sql(where, cap_param='cap_plus')
        params['cap_plus'] = cap + 1 - len(named)
    n = len(named) + int((await session.execute(text(sql), params)).scalar_one())
    return Total.of_count(n, cap) if cap is not None else Total.exact(n)


__all__ = [
    'SELECTION_CHUNK',
    'BuiltList',
    'HiddenList',
    'ListSpec',
    'LockedMode',
    'Page',
    'SelectionChunk',
    'buckets_of',
    'build',
    'count',
    'count_selection',
    'count_spec',
    'hidden_of',
    'library_scope',
    'page_keys',
    'project_of',
    'resolve_selection',
    'resolve_spec',
    'selection_watermark',
    'spec_of',
    'summary_vis_of',
    'walk_rows',
]
