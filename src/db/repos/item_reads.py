"""Pages, locate and hidden counts of the object list (15b P1, P4, P5, section 7).

A page is the keys of one keyset-ordered slice of ``item_state`` plus the sort values a cursor needs;
:func:`src.db.repos.item_records.load_item_records` then reads the items by those keys. Two paths
(15b section 7): up to ``T_SORT`` matching rows are read and sorted (the sort path); more walk the
sort's index in order and filter (the walk path). The first page chooses; its choice rides in the
cursor. A class filter of up to 16 classes on the ``updated_at`` sort reads one branch per class and
validated value, each on the index ``(project_id, class_id, class_validated, updated_at DESC,
crop_id DESC)`` (X2), joined by ``UNION ALL`` (P1).

Every function takes a session already inside ``project_tx``. SQL is built with SQLAlchemy Core from
fixed fragments; every value is bound.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from sqlalchemy import literal_column, select, text, union_all

from src.config.faces import faces_enabled
from src.db.models.classes import ProjectClass
from src.db.models.projects import Project
from src.db.queries.item_filter import FilterScope, FilterSql, item_filter_sql, set_fields
from src.db.queries.item_filter.cluster import SERVING_PARTITION
from src.db.queries.keyset import (
    CursorState,
    Direction,
    Keyset,
    Segment,
    SortKey,
    SortSpec,
    ValueKind,
    before_clause,
    before_segments,
    keyset_clause,
    order_terms,
    sort_spec,
)
from src.db.queries.totals import count_items, estimate_matches, exact_total
from src.db.repos import embedding_spaces, settings as settings_repo
from src.db.repos.analysers import detector_analyser_ids
from src.db.repos.item_walks import WalkSource, items_walk
from src.db.repos.text_search import word_item_keys
from src.db.repos.training_set import read_choice
from src.domain.embedding_spaces import Target
from src.domain.item_text import item_text_words
from src.domain.list_totals import T_SORT, TOTAL_CAP, Total, path_for_estimate
from src.domain.training_choice import detector_ref
from src.utils.class_names import normalize_class_name


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy import Select
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.item_filter import ItemFilter

# The most classes a class filter reads as separate branches (two per class: validated or not).
MAX_CLASS_BRANCHES = 16
_DETECTION_JOIN = (
    'LEFT JOIN detections d ON d.item_key = s.item_key AND d.analyser_id = s.detector_analyser_id'
)
# the join names the project beside the key: the result tables' indexes lead with ``project_id``, and
# the planner reads one only when the project is a condition on the joined table itself
_SCORE_JOIN = (
    'LEFT JOIN item_scores sc ON sc.item_key = s.item_key AND sc.kind = :flt_score_kind '
    'AND sc.project_id = :flt_project'
)
# ``vlm_confidence`` is a text column, so ordering it would order its words (high, low, medium):
# hard cases come first, an unrecorded or unknown value as the hardest.
_VLM_CONFIDENCE_RANK = (
    "CASE s.vlm_confidence WHEN 'low' THEN 1 WHEN 'medium' THEN 2 WHEN 'high' THEN 3 ELSE 0 END"
)
# a missing detector confidence ranks below every real one (they lie in [0, 1]); a nullable key would
# put every row without one after all rows with one, whatever their VLM rank
_DETECTOR_CONFIDENCE_LAST = 'coalesce(s.detector_confidence, -1.0)'
_PROBE_JOIN = (
    'LEFT JOIN probe_predictions pp ON pp.item_key = s.item_key AND pp.project_id = :flt_project'
)
# P8: an item with a score in the serving partition. The planner may start from the membership
# index X23 (``partition_id, score, subject_key``), or X22 when a cluster filter names clusters.
_MEMBER_SCORE_JOIN = (
    f'JOIN cluster_memberships m ON m.partition_id = {SERVING_PARTITION} '
    'AND m.subject_key = s.item_key AND m.score IS NOT NULL'
)


@dataclass(frozen=True)
class ObjectSort:
    """A sort of the object list: its keys, the joins they need and whether the sort's index can
    be walked (otherwise only the sort path reads it)."""

    spec: SortSpec
    joins: str = ''
    walkable: bool = True
    params: Mapping[str, Any] | None = None
    # the rows before an item can be counted in reverse sort order on the sort's own ``item_state``
    # index (P5 b); a sort without such an index counts them unordered
    rank_in_order: bool = False
    # the index of another table the walk path reads instead of ``item_state`` (``item_walks``)
    walk: WalkSource | None = None


# Sorts on ``item_state`` columns: id -> (column, value kind, nullable, walkable).
_STATE_SORTS: dict[str, tuple[str, ValueKind, bool, bool]] = {
    'updated_at': ('s.updated_at', 'timestamptz', False, True),
    'created_at': ('s.created_at', 'timestamptz', False, True),
    'confidence': ('s.class_confidence', 'real', True, True),
    'crop_area_norm': ('s.area', 'real', False, True),
    'crop_rank_in_image': ('s.rank', 'bigint', False, True),
    'detector_confidence': ('s.detector_confidence', 'real', True, True),
    'detector_class_name': ('s.detector_class_name', 'text', True, True),
    'region_score': ('s.region_max_score', 'real', True, False),
    'validated': ('s.class_validated', 'boolean', False, False),
    'class_name': (
        'array_position(CAST(:flt_ids_by_name AS integer[]), s.class_id)',
        'bigint',
        True,
        False,
    ),
}
_BY_ITEM_KEY = ('s.item_key', 'bigint')
# Sorts that join another table: id -> (column, join, bound values).
_JOINED_SORTS: dict[str, tuple[str, str, dict[str, Any]]] = {
    'blur_lap_ratio': ('d.blur_lap_ratio', _DETECTION_JOIN, {}),
    'mistakenness_score': ('sc.score', _SCORE_JOIN, {'flt_score_kind': 'mistakenness'}),
    'uniqueness_score': ('sc.score', _SCORE_JOIN, {'flt_score_kind': 'uniqueness'}),
    'probe_entropy': ('pp.entropy', _PROBE_JOIN, {}),
}


def object_sort(sort_id: str) -> ObjectSort:
    """The keyset form of a ``GET /crops`` sort id (``<field>:<asc|desc>``, from
    :func:`~src.services.curation.crop_browse.parse_crop_sort`).

    Raises:
        ValueError: an unknown sort field or direction.
    """
    field, _, direction = sort_id.partition(':')
    if direction not in ('asc', 'desc'):
        msg = f'unknown sort direction {direction!r}'
        raise ValueError(msg)
    way: Direction = 'asc' if direction == 'asc' else 'desc'
    if field == 'crop_id':
        return ObjectSort(
            sort_spec(sort_id, [], tiebreak='s.crop_id', tiebreak_kind='uuid', direction=way)
        )
    if field == 'vlm_confidence_rank':
        # the VLM's confidence from low to high, then the detector's from high to low: the two
        # keys run in opposite directions, and no index holds the order (the sort path only)
        against: Direction = 'desc' if way == 'asc' else 'asc'
        keys = [
            SortKey(_VLM_CONFIDENCE_RANK, 'bigint', way),
            SortKey(_DETECTOR_CONFIDENCE_LAST, 'real', against),
        ]
        spec = sort_spec(sort_id, keys, tiebreak=_BY_ITEM_KEY[0], tiebreak_kind='bigint')
        return ObjectSort(spec, walkable=False)
    if field == 'cluster_score':
        key = SortKey('m.score', 'real', way)
        spec = sort_spec(sort_id, [key], tiebreak=_BY_ITEM_KEY[0], tiebreak_kind='bigint')
        return ObjectSort(spec, _MEMBER_SCORE_JOIN)
    if field in _STATE_SORTS:
        column, kind, nullable, walkable = _STATE_SORTS[field]
        key = SortKey(column, kind, way, nullable)
        if field == 'detector_confidence':
            # the order of ix_item_state_detector_confidence (project_id, detector_confidence DESC,
            # item_key): the key and the item key run in opposite directions
            spec = sort_spec(
                sort_id,
                [key],
                tiebreak=_BY_ITEM_KEY[0],
                tiebreak_kind='bigint',
                opposite=True,
            )
        else:
            spec = sort_spec(sort_id, [key], tiebreak='s.crop_id', tiebreak_kind='uuid')
        return ObjectSort(
            spec,
            walkable=walkable,
            rank_in_order=field == 'updated_at',
            walk=items_walk(field, sort_id, way),
        )
    if field in _JOINED_SORTS:
        column, join, params = _JOINED_SORTS[field]
        key = SortKey(column, 'real', way, nullable=True)
        spec = sort_spec(sort_id, [key], tiebreak=_BY_ITEM_KEY[0], tiebreak_kind='bigint')
        return ObjectSort(spec, join, params=params)
    msg = f'unknown sort field {field!r}'
    raise ValueError(msg)


async def class_ids_by_name(session: AsyncSession, project_id: uuid.UUID) -> list[int]:
    """The project's class ids in registry name order (the ``class_name`` sort)."""
    rows = await session.execute(
        select(ProjectClass.class_id)
        .where(ProjectClass.project_id == project_id, ~ProjectClass.deprecated)
        .order_by(ProjectClass.name_key, ProjectClass.class_id)
    )
    return [r[0] for r in rows]


# Filter fields that read a photo's coordinates, which the project's location policy governs.
_LOCATION_FIELDS = frozenset({'geo_bbox', 'geo_polygon', 'has_location'})


_FACE_FIELDS = frozenset({'face_eyes', 'face_smiling', 'min_face_sharpness'})


async def _faces_served(session: AsyncSession, project_id: uuid.UUID) -> bool:
    """Whether the bound project's faces may answer a face filter: a workspace (its faces are the ones its own stage
    ``face_traits`` stored) while the deployment allows faces. A library keeps its faces behind its people routes."""
    kind = (
        await session.execute(select(Project.kind).where(Project.id == project_id))
    ).scalar_one()
    return kind == 'workspace' and faces_enabled()


async def _item_space(session: AsyncSession, project_id: uuid.UUID) -> dict[str, Any]:
    """The primary item space's table and id for the ``embedding_state`` filter; refused (a
    ``ValueError``, the route's 400) when the project has no primary item space."""
    space = await embedding_spaces.get_primary_space(session, project_id, Target.ITEM)
    if space is None:
        msg = 'embedding_state needs a primary item embedding space and this project has none'
        raise ValueError(msg)
    return {'item_vector_table': space.vector_table, 'item_space_id': space.id}


async def _item_words(session: AsyncSession, f: ItemFilter) -> dict[str, Any]:
    """The ``item_text`` words and the keys of the word probe (``txt.word_items``, X25); a
    ``ValueError`` (the route's 400) for a text the word copy cannot be asked."""
    if f.item_text is None:
        return {}
    words = item_text_words(f.item_text)
    return {'item_words': words, 'item_words_keys': await word_item_keys(session, words)}


async def _training_scope(
    session: AsyncSession,
    project_id: uuid.UUID,
    f: ItemFilter,
    excluded_detector_ids: tuple[int, ...] | None,
) -> dict[str, Any]:
    """The analyser ids of the ``detectors`` filter and, for ``in_training_set``, of the detectors
    switched off: the caller's ``excluded_detector_ids`` (an export resolves its own once) or the
    saved choice's. A detector with no analyser adds nothing (no object can carry it). Nothing is
    read when neither field is set."""
    out: dict[str, Any] = {}
    if f.detectors:
        named = await detector_analyser_ids(session, [detector_ref(i) for i in f.detectors])
        out['detector_family'] = tuple(sorted({a for ids in named.values() for a in ids}))
    if f.in_training_set is not None:
        if excluded_detector_ids is None:
            off = (await read_choice(session, project_id)).excluded
            found = await detector_analyser_ids(session, off)
            excluded_detector_ids = tuple(sorted({a for ids in found.values() for a in ids}))
        out['excluded_detector_ids'] = tuple(excluded_detector_ids)
    return out


async def class_names_of(
    session: AsyncSession, project_id: uuid.UUID, class_ids: Sequence[int]
) -> dict[int, str]:
    """The registry's name of each class id of ``class_ids`` (the primary key ``(project_id, class_id)``);
    an id the project lacks is absent. A video's object track stores the name, never the id."""
    if not class_ids:
        return {}
    rows = await session.execute(
        select(ProjectClass.class_id, ProjectClass.name).where(
            ProjectClass.project_id == project_id, ProjectClass.class_id.in_(sorted(set(class_ids)))
        )
    )
    return {r.class_id: r.name for r in rows}


def live_class_ids(classes: Sequence[Any]) -> dict[str, int]:
    """The class each name key stands for (rows of ``project_classes``; a deprecated class answers to none)."""
    return {r.name_key: r.class_id for r in classes if not r.deprecated}


def class_family(classes: Sequence[Any], roots: set[int]) -> tuple[int, ...]:
    """``roots`` and every class merged into one of them."""
    return tuple(sorted(roots | {r.class_id for r in classes if r.merged_into in roots}))


async def resolve_scope(
    session: AsyncSession,
    project_id: uuid.UUID,
    f: ItemFilter,
    *,
    excluded_detector_ids: tuple[int, ...] | None = None,
) -> FilterScope:
    """The class ids a filter's names and ``class_id`` mean: each class and every class merged
    into it (15a section 7). A name the registry lacks is a detector proposal. The location policy
    is read when the filter has a location field, and the words of an ``item_text`` are probed
    (so the caller's session is inside its ``project_tx``). The detectors of a ``detectors`` or
    ``in_training_set`` filter become analyser ids (see :func:`_training_scope`)."""
    fields = set_fields(f)
    policy = (
        await settings_repo.location_policy_in(session, project_id)
        if fields & _LOCATION_FIELDS
        else None
    )
    space = await _item_space(session, project_id) if 'embedding_state' in fields else {}
    if fields & _FACE_FIELDS:
        space['faces_served'] = await _faces_served(session, project_id)
    space |= await _item_words(session, f)
    space |= await _training_scope(session, project_id, f, excluded_detector_ids)
    wanted = {'class_names', 'exclude_class_names', 'class_id'} & fields
    if not wanted:
        return FilterScope(location_policy=policy, project_id=project_id, **space)
    rows = (
        await session.execute(
            select(
                ProjectClass.class_id,
                ProjectClass.name_key,
                ProjectClass.merged_into,
                ProjectClass.deprecated,
            ).where(ProjectClass.project_id == project_id)
        )
    ).all()
    class_id_by_name = live_class_ids(rows)

    def resolve(names: Sequence[str]) -> tuple[set[int], tuple[str, ...]]:
        known = {n: class_id_by_name.get(normalize_class_name(n)) for n in names}
        return {c for c in known.values() if c is not None}, tuple(
            n for n, c in known.items() if c is None
        )

    named, proposals = resolve(f.class_names)
    excluded, _ = resolve(f.exclude_class_names)
    return FilterScope(
        class_family=class_family(rows, named),
        proposal_names=proposals,
        exclude_family=class_family(rows, excluded),
        class_id_family=class_family(rows, {f.class_id}) if f.class_id is not None else (),
        location_policy=policy,
        project_id=project_id,
        **space,
    )


@dataclass(frozen=True)
class PageRows:
    """The rows of one page (each a mapping with ``item_key``, ``crop_id`` and the sort columns
    ``k0, k1, ...``), at most ``limit + 1`` of them, and the path that read them."""

    rows: list[Mapping[str, Any]]
    path: str


def _keyset(sort: SortSpec, state: CursorState | None, seg: Segment) -> Keyset:
    return keyset_clause(sort, None if state is None else state.after, seg)


def _inner(
    sort: ObjectSort,
    where: FilterSql,
    state: CursorState | None,
    seg: Segment,
    limit: int,
    *,
    ordered: bool,
    walk: bool = False,
) -> tuple[Select[Any], dict[str, Any]]:
    """``SELECT s.item_key, s.crop_id, <keys> FROM item_state s <joins> WHERE ... LIMIT limit``; on
    the walk path of a sort with a walk source, the keys are read from that source's index."""
    source = sort.walk if walk else None
    spec = sort.spec if source is None else source.spec
    keyset = _keyset(spec, state, seg)
    from_sql = 'item_state s ' + sort.joins if source is None else source.from_sql
    bound = () if source is None else source.conditions
    conditions = ['s.project_id = :flt_project', *bound, where.where, keyset.sql]
    statement: Select[Any] = (
        select(text('s.item_key, s.crop_id, ' + spec.select_list()))
        .select_from(text(from_sql))
        .where(text(' AND '.join(c for c in conditions if c)))
        .limit(limit)
    )
    if ordered:
        statement = statement.order_by(text(order_terms(spec, seg)))
    return statement, {**where.params, **keyset.params, **(sort.params or {})}


def _branch_scope_filter(f: ItemFilter, scope: FilterScope) -> bool:
    """Whether a class filter reads as one branch per class and validated value (P1)."""
    fields = set_fields(f)
    return (
        'class_names' in fields
        and 'label_validated' not in fields
        and 'class_id' not in fields
        and not scope.proposal_names
        and 0 < len(scope.class_family) <= MAX_CLASS_BRANCHES
    )


async def _read_branches(
    session: AsyncSession,
    project_id: uuid.UUID,
    f: ItemFilter,
    scope: FilterScope,
    sort: ObjectSort,
    state: CursorState | None,
    limit: int,
    extra: Sequence[str],
) -> list[Mapping[str, Any]]:
    rest = item_filter_sql(f.model_copy(update={'class_names': []}), scope, extra=extra)
    keyset = _keyset(sort.spec, state, 'v')
    params: dict[str, Any] = {**rest.params, **keyset.params, 'flt_project': project_id}
    branches = []
    for i, class_id in enumerate(scope.class_family):
        for validated in (True, False):
            name = f'flt_branch_{i}_{int(validated)}'
            params[f'{name}_class'] = class_id
            conditions = [
                's.project_id = :flt_project',
                f's.class_id = :{name}_class',
                f's.class_validated = {"TRUE" if validated else "FALSE"}',
                rest.where,
                keyset.sql,
            ]
            branches.append(
                select(text('s.item_key, s.crop_id, ' + sort.spec.select_list()))
                .select_from(text('item_state s'))
                .where(text(' AND '.join(c for c in conditions if c)))
                .order_by(text(order_terms(sort.spec, 'v')))
                .limit(limit)
            )
    merged = union_all(*branches).subquery('b')
    outer: Select[Any] = (
        select(literal_column('b.*'))
        .select_from(merged)
        .order_by(text(order_terms(sort.spec, 'v', labelled=True)))
        .limit(limit)
    )
    return [dict(r._mapping) for r in await session.execute(outer, params)]


async def _read_segment(
    session: AsyncSession,
    project_id: uuid.UUID,
    sort: ObjectSort,
    where: FilterSql,
    state: CursorState | None,
    seg: Segment,
    limit: int,
    *,
    guarded: bool,
    walk: bool = False,
) -> tuple[list[Mapping[str, Any]], bool]:
    """Rows of one segment and whether the guard tripped (the sort path matched more than
    ``T_SORT`` rows, so the walk path must read the page)."""
    if not guarded:
        statement, params = _inner(sort, where, state, seg, limit, ordered=True, walk=walk)
        rows = await session.execute(statement, {**params, 'flt_project': project_id})
        plain: list[Mapping[str, Any]] = [dict(r._mapping) for r in rows]
        return plain, False
    inner, params = _inner(sort, where, state, seg, T_SORT + 1, ordered=False)
    fenced = inner.subquery('m')
    outer = cast(
        'Select[Any]',
        select(literal_column('m.*'), text('count(*) OVER () AS m_n'))
        .select_from(fenced)
        .order_by(text(order_terms(sort.spec, seg, labelled=True)))
        .limit(limit),
    )
    result: list[Mapping[str, Any]] = [
        dict(r._mapping)
        for r in await session.execute(outer, {**params, 'flt_project': project_id})
    ]
    tripped = bool(result) and result[0]['m_n'] > T_SORT
    return ([] if tripped else result), tripped


def chosen_path(
    sort: ObjectSort, total: Total | None, state: CursorState | None, estimate: int | None = None
) -> str:
    """The path a page reads: the cursor's, else the first page's choice (15b section 7): an exact
    total (a summary sum or a count under its cap) takes the sort path up to ``T_SORT`` rows and the
    walk path above; a capped one takes the path the planner's row ``estimate`` settles when it is
    far from ``T_SORT``; anything else is read by the sort path inside its guard. A sort that
    cannot be walked reads the sort path whatever its total."""
    if state is not None and state.path:
        return state.path
    if not sort.walkable:
        return 'sort'
    if total is not None and not total.capped and not total.unknown:
        return 'sort' if total.n <= T_SORT else 'walk'
    if total is not None and total.capped:
        return path_for_estimate(estimate) or 'guard'
    return 'guard'


async def read_item_page(
    session: AsyncSession,
    project_id: uuid.UUID,
    f: ItemFilter,
    scope: FilterScope,
    sort: ObjectSort,
    *,
    state: CursorState | None,
    limit: int,
    total: Total | None,
    extra: Sequence[str],
) -> PageRows:
    """One page of ``f`` in ``sort`` order after the cursor: up to ``limit + 1`` rows.

    A sort with a missing-last key reads the segment of present values, then the segment of
    missing ones for what the page still lacks (15b section 4)."""
    where = item_filter_sql(f, scope, extra=extra)
    path = chosen_path(sort, total, state)
    if path == 'guard' and total is not None and total.capped:
        estimate = await estimate_matches(
            session, project_id, where, joins=sort.joins, params=sort.params
        )
        path = chosen_path(sort, total, state, estimate)
    wanted = limit + 1
    if sort.spec.sort_id.startswith('updated_at:') and _branch_scope_filter(f, scope):
        branched = await _read_branches(session, project_id, f, scope, sort, state, wanted, extra)
        return PageRows(branched, path if path != 'guard' else 'sort')
    segments: list[Segment] = ['v', 'n'] if sort.spec.nullable_index is not None else ['v']
    if state is not None:
        segments = segments[segments.index(state.seg) :]
    rows: list[Mapping[str, Any]] = []
    for seg in segments:
        seg_state = state if state is not None and seg == state.seg else None
        got, tripped = await _read_segment(
            session,
            project_id,
            sort,
            where,
            seg_state,
            seg,
            wanted - len(rows),
            guarded=path == 'guard',
            walk=path == 'walk',
        )
        if tripped:
            path = 'walk'
            got, _ = await _read_segment(
                session,
                project_id,
                sort,
                where,
                seg_state,
                seg,
                wanted - len(rows),
                guarded=False,
                walk=True,
            )
        elif path == 'guard':
            path = 'sort'
        rows.extend(got)
        if len(rows) >= wanted:
            break
    return PageRows(rows, 'sort' if path == 'guard' else path)


@dataclass(frozen=True)
class LocateRows:
    """What locating an item reads: its own row, the count of rows before it (capped) and the
    row right before it. ``own`` is ``None`` when the item is absent or filtered out."""

    own: Mapping[str, Any] | None
    before: Total | None
    previous: Mapping[str, Any] | None
    exists: bool


async def locate_rows(
    session: AsyncSession,
    project_id: uuid.UUID,
    f: ItemFilter,
    scope: FilterScope,
    sort: ObjectSort,
    crop_id: uuid.UUID,
    *,
    extra: Sequence[str],
) -> LocateRows:
    """P5: the item (``items`` by its unique crop id, then the filter), the rows before it counted
    to ``TOTAL_CAP`` and the one row before it."""
    present = await session.execute(
        text('SELECT 1 FROM items WHERE project_id = :flt_project AND crop_id = :flt_crop'),
        {'flt_project': project_id, 'flt_crop': crop_id},
    )
    if present.first() is None:
        return LocateRows(None, None, None, exists=False)
    where = item_filter_sql(f, scope, extra=extra)
    own_statement = (
        select(text('s.item_key, s.crop_id, ' + sort.spec.select_list()))
        .select_from(text('item_state s ' + sort.joins))
        .where(
            text(
                ' AND '.join(
                    c
                    for c in ['s.project_id = :flt_project', 's.crop_id = :flt_crop', where.where]
                    if c
                )
            )
        )
    )
    base = {**where.params, **(sort.params or {}), 'flt_project': project_id, 'flt_crop': crop_id}
    own = (await session.execute(own_statement, base)).first()
    if own is None:
        return LocateRows(None, None, None, exists=True)
    row = dict(own._mapping)
    values = _decode_row(sort.spec, row)
    before = before_clause(sort.spec, values)
    ahead = FilterSql(
        ' AND '.join(c for c in [where.where, before.sql] if c), {**where.params, **before.params}
    )
    rank = await count_items(
        session,
        project_id,
        ahead,
        cap=TOTAL_CAP,
        joins=sort.joins,
        order=order_terms(sort.spec, 'v', reverse=True) if sort.rank_in_order else None,
    )
    previous = None
    if rank.n or rank.unknown:
        for seg, keyset in before_segments(sort.spec, values):
            conditions = ['s.project_id = :flt_project', where.where, keyset.sql]
            previous_statement = (
                select(text('s.item_key, s.crop_id, ' + sort.spec.select_list()))
                .select_from(text('item_state s ' + sort.joins))
                .where(text(' AND '.join(c for c in conditions if c)))
                .order_by(text(order_terms(sort.spec, seg, reverse=True)))
                .limit(1)
            )
            found = (await session.execute(previous_statement, {**base, **keyset.params})).first()
            if found is not None:
                previous = dict(found._mapping)
                break
    return LocateRows(row, rank, previous, exists=True)


def _decode_row(sort: SortSpec, row: Mapping[str, Any]) -> list[Any]:
    return [row[f'k{i}'] for i in range(len(sort.keys))]


async def ids_to_item_keys(
    session: AsyncSession, project_id: uuid.UUID, crop_ids: Sequence[uuid.UUID]
) -> list[int]:
    """The ``item_key`` of each crop id that exists, in the order given (the ``ids`` lookup)."""
    rows = await session.execute(
        select(text('item_key, crop_id'))
        .select_from(text('items'))
        .where(text('project_id = :flt_project AND crop_id = ANY(CAST(:flt_crops AS uuid[]))')),
        {'flt_project': project_id, 'flt_crops': list(crop_ids)},
    )
    found = {r.crop_id: r.item_key for r in rows}
    return [found[c] for c in crop_ids if c in found]


@dataclass(frozen=True)
class HiddenResult:
    test_holdout: int
    excluded: int
    capped: bool


async def hidden_counts_rows(
    session: AsyncSession,
    project_id: uuid.UUID,
    f: ItemFilter,
    scope: FilterScope,
    *,
    include_test: bool,
    include_excluded: bool,
    extra_filter: Sequence[str] = (),
) -> HiddenResult:
    """The items matching ``f`` and ``extra_filter`` (the list's own conjuncts beyond its filter
    fields) that the list hides: a summary sum when that is summary keys alone (P3), else a capped
    count (P4) per hidden kind. A kind the page includes counts 0."""
    where = item_filter_sql(f, scope, extra=extra_filter)
    counts: dict[str, Total] = {}
    for kind, column, shown in (
        ('test_holdout', 'holdout', include_test),
        ('excluded', 'excluded', include_excluded),
    ):
        if shown:
            counts[kind] = Total.exact(0)
            continue
        flags = {'holdout': column == 'holdout' or None, 'excluded': column == 'excluded' or None}
        exact = (
            None
            if extra_filter
            else await exact_total(session, f, scope, project_id=project_id, **flags)
        )
        if exact is None:
            hidden = FilterSql(
                ' AND '.join(c for c in [where.where, f's.{column}'] if c), where.params
            )
            exact = await count_items(session, project_id, hidden, cap=TOTAL_CAP)
        counts[kind] = exact
    return HiddenResult(
        counts['test_holdout'].n,
        counts['excluded'].n,
        capped=any(t.capped or t.unknown for t in counts.values()),
    )
