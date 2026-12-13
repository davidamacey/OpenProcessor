"""The cluster screens' reads of the serving partition: cards, representatives and facets (15b P7, P13,
rows 10 to 13).

A card is read from ``sum_cluster_card`` (the roll-up the partition fill and the compactor keep) plus the
deltas not yet compacted, in one pass (P7); under an item filter the same numbers are counted over the
filtered members in one set-based statement (P13). The tabs a card counts are the review tabs of
:data:`CARD_TABS`, in the order ``sum_cluster_card.review_n`` is written
(:data:`~src.db.repos.sum_cluster_sql.CLUSTER_TABS`); a tab that is not in that order is not counted and
is left out of a card, never shown as 0. A partition whose summaries are still being filled answers
:attr:`Serving.filling` and no rows: a partial number would read as a real one.

Every function takes a session already inside ``project_tx``. Statements are constants or built from
constants; every value is bound.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import text

from src.db.queries.keyset import SortKey, keyset_clause, order_terms, sort_spec
from src.db.repos.sum_cluster_sql import CLUSTER_TABS
from src.domain import review_tabs
from src.domain.derived_keys import cache_key
from src.domain.item_geometry import crop_revision


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter import FilterSql

CLUSTER_REVIEW_TABS: Final[tuple[str, ...]] = (
    'all',
    'detector_disagreements',
    'outliers',
    'vlm_low_conf',
    'mismatches',
)
"""The review tabs a cluster card and the cluster facets name, in the order they are shown. Each is a
``review_tab`` filter value of ``GET /crops``."""

CARD_TABS: Final[tuple[str, ...]] = tuple(t for t in CLUSTER_REVIEW_TABS if t in CLUSTER_TABS)
"""The tabs a card counts: the shown tabs the cluster summaries count."""

_SERVING = text(
    'SELECT a.serving_partition_id, COALESCE(a.pending_partition_id = a.serving_partition_id, false) '
    'FROM cluster_activations a '
    "WHERE a.project_id = :p AND a.target = 'item' AND a.level = 'class' "
    'AND a.embedding_field = (SELECT sp.vector_field FROM embedding_spaces sp '
    "WHERE sp.project_id = :p AND sp.target = 'item' AND sp.role = 'primary')"
)

_CARD_ROWS = text(
    """WITH pend AS (
  SELECT d.cluster_uid, sum(d.n) AS n_live, sum(d.m[2]) AS labelled, sum(d.m[3]) AS validated,
    sum(d.m[4]) AS conf_n, sum(d.conf_sum) AS conf_sum, max(d.max_updated) AS max_updated
  FROM sum_deltas d WHERE d.project_id = :p AND d.kind = 7 AND d.partition_id = :part
    AND (CAST(:only AS uuid) IS NULL OR d.cluster_uid = CAST(:only AS uuid))
  GROUP BY d.cluster_uid)
SELECT cluster_uid, coalesce(c.n_live, 0) + coalesce(d.n_live, 0) AS n,
  coalesce(c.labelled_live, 0) + coalesce(d.labelled, 0) AS labelled,
  coalesce(c.validated_live, 0) + coalesce(d.validated, 0) AS validated,
  coalesce(c.conf_n_live, 0) + coalesce(d.conf_n, 0) AS conf_n,
  coalesce(c.conf_sum_live, 0) + coalesce(d.conf_sum, 0) AS conf_sum,
  greatest(c.max_updated_live, d.max_updated) AS max_updated,
  c.review_n, c.top_class_ids, c.top_class_n, c.dup_groups
FROM (SELECT * FROM sum_cluster_card WHERE partition_id = :part
  AND (CAST(:only AS uuid) IS NULL OR cluster_uid = CAST(:only AS uuid))) c
  FULL JOIN pend d USING (cluster_uid)
WHERE coalesce(c.n_live, 0) + coalesce(d.n_live, 0) > 0
ORDER BY n DESC, cluster_uid LIMIT :cap"""
)
_PENDING_REVIEW = text(
    'SELECT d.cluster_uid, d.tab, sum(d.n) FROM sum_deltas d '
    'WHERE d.project_id = :p AND d.kind = 9 AND d.partition_id = :part AND d.tab = ANY(:tabs) '
    'AND (CAST(:only AS uuid) IS NULL OR d.cluster_uid = CAST(:only AS uuid)) GROUP BY d.cluster_uid, d.tab'
)
_DETECTORS = text(
    'SELECT cluster_uid, detector_class_name, sum(n_live) FROM sum_cluster_now WHERE partition_id = :part '
    "AND detector_class_name <> '' AND (CAST(:only AS uuid) IS NULL OR cluster_uid = CAST(:only AS uuid)) "
    'GROUP BY cluster_uid, detector_class_name HAVING sum(n_live) > 0'
)
_CLASS_NAMES = text(
    'SELECT class_id, name FROM project_classes WHERE project_id = :p AND class_id = ANY(:ids)'
)
_CURRENT_ITEM_RUN = text(
    "SELECT id FROM near_dup_runs WHERE project_id = :p AND level = 'item' AND status = 'current'"
)

_LIVE_FROM = 'FROM item_state s JOIN cluster_memberships m ON m.partition_id = :part AND m.subject_key = s.item_key'
_DUP_JOIN = "JOIN near_dup_members nm ON nm.run_id = :run AND nm.purpose = 'dedup' AND nm.member_id = s.item_key"
_LIVE_WHERE = 'WHERE s.project_id = :flt_project AND m.cluster_uid IS NOT NULL AND NOT s.excluded AND NOT s.holdout'
_LIVE_MEMBERS = f'{_LIVE_FROM} {_LIVE_WHERE}'
_TAB_COUNTS = ', '.join(
    f'count(*) FILTER (WHERE {review_tabs.sql_predicate(tab, "s", member="m")}) AS tab_{i}'
    for i, tab in enumerate(CARD_TABS)
)


def _filtered_cards_sql(where: str) -> str:
    tail = f' AND {where}' if where else ''
    return (
        "SELECT m.cluster_uid, s.class_id, coalesce(s.detector_class_name, '') AS det, count(*) AS n, "
        'count(*) FILTER (WHERE s.class_validated) AS validated, '
        'count(*) FILTER (WHERE s.detector_confidence IS NOT NULL) AS conf_n, '
        'coalesce(sum(s.detector_confidence::float8), 0) AS conf_sum, max(s.updated_at) AS max_updated'
        f'{", " + _TAB_COUNTS if _TAB_COUNTS else ""} '
        f'{_LIVE_MEMBERS}{tail} GROUP BY m.cluster_uid, s.class_id, 3'
    )  # nosec B608  constants and the filter's own bound text


def _filtered_dups_sql(where: str) -> str:
    tail = f' AND {where}' if where else ''
    return (
        'SELECT m.cluster_uid, count(DISTINCT nm.group_id) '
        f'{_LIVE_FROM} {_DUP_JOIN} {_LIVE_WHERE}{tail} GROUP BY m.cluster_uid'
    )  # nosec B608  constants and the filter's own bound text


_REPRESENTATIVES = text(
    """SELECT u.cluster_uid, r.crop_id, r.score, r.class_name, r.bbox, r.content_sha256, r.imohash
FROM unnest(CAST(:uids AS uuid[])) WITH ORDINALITY AS u(cluster_uid, ord)
CROSS JOIN LATERAL (
  SELECT s.crop_id, m.score, pc.name AS class_name, m.subject_key, s.bbox, ph.content_sha256, ph.imohash
  FROM cluster_memberships m JOIN item_state s ON s.item_key = m.subject_key AND s.project_id = :p
    JOIN photos ph ON ph.photo_key = s.photo_key
    LEFT JOIN project_classes pc ON pc.project_id = s.project_id AND pc.class_id = s.class_id
  WHERE m.partition_id = :part AND m.cluster_uid = u.cluster_uid AND NOT s.excluded AND NOT s.holdout
  ORDER BY m.score DESC NULLS LAST, m.subject_key DESC LIMIT :per) r
ORDER BY u.ord, r.score DESC NULLS LAST, r.subject_key DESC"""
)
CLUSTER_PAGE_SORT: Final = sort_spec(
    'cluster_representatives',
    [SortKey('c.n_live', 'bigint', 'desc')],
    tiebreak='c.cluster_uid',
    tiebreak_kind='uuid',
    opposite=True,
)
"""Live size, largest first, then the cluster: the page order and its keyset (``k0``, ``k1``)."""
_CLUSTER_PAGE = (
    'SELECT {select} FROM sum_cluster_card c WHERE c.partition_id = :part AND c.n_live > 0 {class_test}'
    '{after}ORDER BY {order} LIMIT :lim'
)
_HAS_CLASS = (
    'AND EXISTS (SELECT 1 FROM sum_cluster_class_now k WHERE k.partition_id = c.partition_id '
    'AND k.cluster_uid = c.cluster_uid AND k.class_id = :cid GROUP BY k.cluster_uid HAVING sum(k.n) > 0) '
)

CONFIDENCE_BINS: Final = 10
"""Fixed bins of 0.1 over the detector confidence; the last has no upper bound."""
MAX_DETECTOR_CLASSES: Final = 20
MAX_CLASS_SOURCES: Final = 50


@dataclass(frozen=True)
class Serving:
    partition_id: uuid.UUID
    filling: bool
    """The partition's summaries are still being written (the predicate of ``PartitionRow.filling``):
    its counts are unknown."""


@dataclass(frozen=True)
class CardRow:
    """The numbers of one card, before the wire derives its fields from them."""

    cluster_uid: uuid.UUID
    n: int
    labelled: int
    validated: int
    conf_n: int
    conf_sum: float
    max_updated: dt.datetime | None
    review: dict[str, int]
    """Members in each counted tab; a tab not counted for this cluster is absent."""
    top_classes: list[tuple[str, int]]
    """Up to three ``(class name, members)``, most members first, ties by name."""
    detectors: dict[str, int]
    """Members by the detector's class (members with no detector class are not listed)."""
    dup_groups: int


@dataclass(frozen=True)
class Representative:
    cluster_uid: uuid.UUID
    crop_id: uuid.UUID
    score: float | None
    class_name: str | None
    cache_key: str
    revision: int


async def serving(session: AsyncSession, project_id: uuid.UUID) -> Serving | None:
    """The partition the project serves for items, ``None`` when none does."""
    row = (await session.execute(_SERVING, {'p': project_id})).first()
    return None if row is None else Serving(row[0], bool(row[1]))


async def _class_names(
    session: AsyncSession, project_id: uuid.UUID, class_ids: set[int]
) -> dict[int, str]:
    if not class_ids:
        return {}
    rows = await session.execute(_CLASS_NAMES, {'p': project_id, 'ids': sorted(class_ids)})
    return {int(i): str(name) for i, name in rows}


def _top(names: dict[int, str], counted: Sequence[tuple[int, int]]) -> list[tuple[str, int]]:
    named = [(names[i], n) for i, n in counted if i in names and n > 0]
    return sorted(named, key=lambda t: (-t[1], t[0]))[:3]


async def _detector_counts(
    session: AsyncSession, part: uuid.UUID, only: uuid.UUID | None
) -> dict[uuid.UUID, dict[str, int]]:
    found: dict[uuid.UUID, dict[str, int]] = {}
    for uid, det, n in await session.execute(_DETECTORS, {'part': part, 'only': only}):
        found.setdefault(uid, {})[str(det)] = int(n)
    return found


async def card_rows(
    session: AsyncSession,
    project_id: uuid.UUID,
    part: uuid.UUID,
    *,
    cap: int,
    only: uuid.UUID | None = None,
) -> list[CardRow]:
    """P7: every cluster of ``part`` with a live member (``only``: that one cluster), the largest
    ``cap`` first. The counts are the card row plus the pending deltas (exact); the derived fields are
    the card row's and lag by at most one compaction. A cluster with no card row yet has no derived
    fields and no counted tab."""
    rows = (
        await session.execute(_CARD_ROWS, {'p': project_id, 'part': part, 'cap': cap, 'only': only})
    ).all()
    pending: dict[tuple[uuid.UUID, str], int] = {
        (uid, str(tab)): int(n)
        for uid, tab, n in await session.execute(
            _PENDING_REVIEW,
            {'p': project_id, 'part': part, 'tabs': list(CARD_TABS), 'only': only},
        )
    }
    names = await _class_names(
        session, project_id, {int(i) for r in rows for i in (r.top_class_ids or [])}
    )
    detectors = await _detector_counts(session, part, only)
    position = {tab: CLUSTER_TABS.index(tab) for tab in CARD_TABS}
    return [
        CardRow(
            cluster_uid=r.cluster_uid,
            n=int(r.n),
            labelled=int(r.labelled),
            validated=int(r.validated),
            conf_n=int(r.conf_n),
            conf_sum=float(r.conf_sum),
            max_updated=r.max_updated,
            review={}
            if r.review_n is None
            else {
                tab: int(r.review_n[position[tab]]) + pending.get((r.cluster_uid, tab), 0)
                for tab in CARD_TABS
            },
            top_classes=_top(
                names, list(zip(r.top_class_ids or [], r.top_class_n or [], strict=True))
            ),
            detectors=detectors.get(r.cluster_uid, {}),
            dup_groups=int(r.dup_groups or 0),
        )
        for r in rows
    ]


async def filtered_card_rows(
    session: AsyncSession,
    project_id: uuid.UUID,
    part: uuid.UUID,
    where: FilterSql,
    *,
    cap: int,
) -> list[CardRow]:
    """P13: the same numbers counted over the live members ``where`` selects, one statement grouped
    by cluster, class and detector class, the largest ``cap`` clusters first."""
    params: dict[str, Any] = {**where.params, 'flt_project': project_id, 'part': part}
    rows = (await session.execute(text(_filtered_cards_sql(where.where)), params)).all()
    run = (await session.execute(_CURRENT_ITEM_RUN, {'p': project_id})).scalar()
    dups: dict[uuid.UUID, int] = {}
    if run is not None:
        dup_rows = await session.execute(
            text(_filtered_dups_sql(where.where)), {**params, 'run': run}
        )
        dups = {uid: int(n) for uid, n in dup_rows}
    names = await _class_names(
        session, project_id, {int(r.class_id) for r in rows if r.class_id is not None}
    )
    by_cluster: dict[uuid.UUID, list[Any]] = {}
    for r in rows:
        by_cluster.setdefault(r.cluster_uid, []).append(r)
    cards: list[CardRow] = []
    for uid, group in by_cluster.items():
        by_class: dict[int, int] = {}
        detectors: dict[str, int] = {}
        for r in group:
            if r.class_id is not None:
                by_class[int(r.class_id)] = by_class.get(int(r.class_id), 0) + int(r.n)
            if r.det:
                detectors[str(r.det)] = detectors.get(str(r.det), 0) + int(r.n)
        updated = [r.max_updated for r in group if r.max_updated is not None]
        cards.append(
            CardRow(
                cluster_uid=uid,
                n=sum(int(r.n) for r in group),
                labelled=sum(int(r.n) for r in group if r.class_id is not None),
                validated=sum(int(r.validated) for r in group),
                conf_n=sum(int(r.conf_n) for r in group),
                conf_sum=sum(float(r.conf_sum) for r in group),
                max_updated=max(updated) if updated else None,
                review={
                    tab: sum(int(r._mapping[f'tab_{i}']) for r in group)
                    for i, tab in enumerate(CARD_TABS)
                },
                top_classes=_top(names, list(by_class.items())),
                detectors=detectors,
                dup_groups=dups.get(uid, 0),
            )
        )
    cards.sort(key=lambda c: (-c.n, str(c.cluster_uid)))
    return cards[:cap]


async def representatives(
    session: AsyncSession,
    project_id: uuid.UUID,
    part: uuid.UUID,
    cluster_uids: Sequence[uuid.UUID],
    *,
    per_cluster: int,
) -> dict[uuid.UUID, list[Representative]]:
    """The ``per_cluster`` best-scored live members of each cluster (one statement, a ``LATERAL`` per
    cluster on X22, 15b row 12); a cluster with none is absent."""
    if not cluster_uids or per_cluster <= 0:
        return {}
    rows = await session.execute(
        _REPRESENTATIVES,
        {'p': project_id, 'part': part, 'uids': [str(u) for u in cluster_uids], 'per': per_cluster},
    )
    found: dict[uuid.UUID, list[Representative]] = {}
    for uid, crop_id, score, class_name, bbox, sha256, imohash in rows:
        found.setdefault(uid, []).append(
            Representative(
                uid, crop_id, score, class_name, cache_key(sha256, imohash), crop_revision(bbox)
            )
        )
    return found


async def cluster_page(
    session: AsyncSession,
    part: uuid.UUID,
    *,
    class_id: int | None,
    after: Sequence[Any] | None,
    limit: int,
) -> list[Mapping[str, Any]]:
    """The clusters of ``part`` by live size, largest first, ``limit`` rows after the keyset values
    ``after`` (the first page when ``None``), as rows of ``k0`` (live size) and ``k1`` (cluster); with
    ``class_id`` only the clusters holding a live member of that class (15b row 11)."""
    keyset = keyset_clause(CLUSTER_PAGE_SORT, after)
    sql = _CLUSTER_PAGE.format(
        select=CLUSTER_PAGE_SORT.select_list(),
        class_test='' if class_id is None else _HAS_CLASS,
        after=f'AND {keyset.sql} ' if keyset.sql else '',
        order=order_terms(CLUSTER_PAGE_SORT),
    )  # nosec B608  constants and the keyset's own bound text
    params: dict[str, Any] = {'part': part, 'lim': limit, **keyset.params}
    if class_id is not None:
        params['cid'] = class_id
    return [dict(row._mapping) for row in await session.execute(text(sql), params)]


@dataclass(frozen=True)
class FacetRows:
    """What a cluster's live members look like (15b row 13)."""

    total: int
    validated: int
    unvalidated: int
    confidence_missing: int
    confidence_bins: list[int]
    review_tabs: dict[str, int]
    """The tabs the record can count, by tab id; a tab it cannot count yet is absent."""
    detector_classes: list[tuple[str, int]]
    class_sources: list[tuple[str, int]]


def confidence_edges() -> list[tuple[float, float | None]]:
    """The ``[lo, hi)`` of each detector-confidence bin; the last bin has no ``hi``."""
    edges = [round(i / CONFIDENCE_BINS, 1) for i in range(CONFIDENCE_BINS)]
    return list(zip(edges, [*edges[1:], None], strict=True))


def _facet_summary_sql(tab_sql: dict[str, str]) -> str:
    bins = []
    for i, (_lo, hi) in enumerate(confidence_edges()):
        upper = '' if hi is None else f' AND s.detector_confidence < CAST(:hi{i} AS real)'
        bins.append(
            f'count(*) FILTER (WHERE s.detector_confidence >= CAST(:lo{i} AS real){upper}) AS bin_{i}'
        )
    tabs = [f'count(*) FILTER (WHERE {sql}) AS tab_{i}' for i, sql in enumerate(tab_sql.values())]
    return (
        'SELECT count(*) AS total, count(*) FILTER (WHERE s.class_validated) AS validated, '
        'count(*) FILTER (WHERE NOT s.class_validated) AS unvalidated, '
        'count(*) FILTER (WHERE s.detector_confidence IS NULL) AS missing, '
        + ', '.join([*bins, *tabs])
        + f' {_FACET_FROM}'
    )  # nosec B608  constants and the tab predicates' own bound text


_FACET_FROM = (
    'FROM item_state s JOIN cluster_memberships m ON m.partition_id = :part '
    'AND m.cluster_uid = :uid AND m.subject_key = s.item_key '
    'WHERE s.project_id = :flt_project AND NOT s.excluded AND NOT s.holdout'
)


def _facet_groups_sql(column: str, limit: int) -> str:
    return (
        f'SELECT s.{column}, count(*) AS n {_FACET_FROM} AND s.{column} IS NOT NULL '
        f'GROUP BY s.{column} ORDER BY n DESC, s.{column} LIMIT {int(limit)}'
    )  # nosec B608  constants


async def facet_rows(
    session: AsyncSession, project_id: uuid.UUID, part: uuid.UUID, cluster_uid: uuid.UUID
) -> FacetRows:
    """Three statements over the live members of one cluster on X22: the counts, the detector classes
    and the class sources. A tab is counted by the predicate ``GET /crops?review_tab=`` applies."""
    from src.db.queries.item_filter import review
    from src.db.queries.item_filter.scope import Binder

    binder = Binder()
    tab_sql = {tab: review.tab_sql(tab, binder) for tab in CLUSTER_REVIEW_TABS}
    params: dict[str, Any] = {
        **binder.params,
        'part': part,
        'uid': cluster_uid,
        'flt_project': project_id,
    }
    for i, (lo, hi) in enumerate(confidence_edges()):
        params[f'lo{i}'] = lo
        if hi is not None:
            params[f'hi{i}'] = hi
    row = (await session.execute(text(_facet_summary_sql(tab_sql)), params)).one()
    base = {'part': part, 'uid': cluster_uid, 'flt_project': project_id}
    detectors = await session.execute(
        text(_facet_groups_sql('detector_class_name', MAX_DETECTOR_CLASSES)), base
    )
    sources = await session.execute(
        text(_facet_groups_sql('class_source', MAX_CLASS_SOURCES)), base
    )
    return FacetRows(
        total=int(row.total),
        validated=int(row.validated),
        unvalidated=int(row.unvalidated),
        confidence_missing=int(row.missing),
        confidence_bins=[int(row._mapping[f'bin_{i}']) for i in range(CONFIDENCE_BINS)],
        review_tabs={tab: int(row._mapping[f'tab_{i}']) for i, tab in enumerate(tab_sql)},
        detector_classes=[(str(v), int(n)) for v, n in detectors],
        class_sources=[(str(v), int(n)) for v, n in sources],
    )


def empty_facets() -> FacetRows:
    """The facets of a cluster with no live member (a project that serves no partition)."""
    return FacetRows(0, 0, 0, 0, [0] * CONFIDENCE_BINS, {}, [], [])
