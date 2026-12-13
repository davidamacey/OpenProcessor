"""The cluster list: cards from the serving partition's summaries, then server-side sort and filter.

``GET {P}/clusters`` serves every number a reviewer ranks clusters by, so the client renders and never
recomputes. The numbers are read in one pass from the card rows of the serving partition and the deltas
not yet compacted (:func:`~src.db.repos.cluster_card_reads.card_rows`), or counted over the filtered
members when the request carries an item filter; the sort and the card-level filters run over the
cards, and the response says when the read was cut at ``max_clusters``. A partition whose summaries are
still being filled answers ``filling`` and no cards.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, cast

from src.config.project_context import current_project_id, project_api_base
from src.db.queries.item_filter import item_filter_sql, refuse_pending
from src.db.repos import cluster_card_reads as reads
from src.db.repos.cluster_card_reads import CLUSTER_REVIEW_TABS
from src.db.repos.item_reads import resolve_scope
from src.db.session import project_tx
from src.domain.cluster_flags import FLAG_VOCABULARY, ValidationState, card_flags, validation_state
from src.domain.item_filter import ItemFilter
from src.domain.wire_ids import to_wire
from src.schemas.curation.views import HiddenCounts
from src.services.clustering.partitions import display_numbers
from src.services.curation.crop_listing import hidden_wire
from src.services.curation.image_facts import crop_thumbnail_url
from src.services.curation.list_cursor import decode_cursor_state, split_rows
from src.services.curation.wire import display_name_of
from src.utils.class_names import normalize_class_name


if TYPE_CHECKING:
    from collections.abc import Callable

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter import FilterSql
    from src.schemas.curation.clusters import (
        ClusterCard,
        ClusterListResponse,
        ClusterRepresentative,
    )

ClusterSortId = Literal[
    'needs_review_desc',
    'size_desc',
    'size_asc',
    'label_agreement_asc',
    'detector_conf_asc',
    'unvalidated_desc',
    'updated_desc',
    'dominant_class',
]
ValidationFilter = Literal['none', 'partial', 'complete']


@dataclass(frozen=True)
class ClusterListParams:
    item_filter: ItemFilter = field(default_factory=ItemFilter)
    per_cluster: int = 4
    max_clusters: int = 1000
    cluster_uid: uuid.UUID | None = None
    offset: int = 0
    limit: int = 50
    sort: ClusterSortId = 'size_desc'
    dominant_class: tuple[str, ...] = ()
    detector_class: tuple[str, ...] = ()
    min_size: int | None = None
    max_size: int | None = None
    validation_state: ValidationFilter | None = None
    flags: tuple[str, ...] = ()
    needs_review: bool | None = None


@dataclass(frozen=True)
class RepresentativesParams:
    per_cluster: int
    max_clusters: int
    class_id: int | None
    cursor: str | None = None


def row_to_card(row: reads.CardRow) -> ClusterCard:
    """One cluster's numbers as a card (representatives and display number are filled later)."""
    size = row.n
    top_name, top_count = row.top_classes[0] if row.top_classes else (None, 0)
    labelled_total = max(row.labelled, top_count)
    label_agreement = (top_count / labelled_total) if labelled_total else None
    detector_top: str | None = None
    det_share: float | None = None
    if row.detectors:
        detector_top, det_top_n = min(row.detectors.items(), key=lambda kv: (-kv[1], kv[0]))
        det_share = det_top_n / sum(row.detectors.values())
    state: ValidationState = validation_state(size, row.validated)
    named = display_name_of({'class_name': top_name, 'detector_class_name': detector_top}, '')
    # What needs review: the live members no person confirmed (not validated; an import-validated
    # label counts as confirmed, as in the lock rule). Both counts come from the same read.
    needs_review = row.n - row.validated
    return {
        'cluster_uid': str(row.cluster_uid),
        'display_no': None,
        'size': size,
        'validated_count': row.validated,
        'labelled_count': labelled_total,
        'dominant_class_name': top_name,
        'dominant_count': top_count,
        'display_name': named['display_name'],
        'display_name_kind': cast(
            'Literal["class", "detector", "none"]', named['display_name_kind']
        ),
        'near_dup_group_count': row.dup_groups,
        'label_agreement': label_agreement,
        'labelled_share': (labelled_total / size) if size else None,
        'is_unlabeled': labelled_total == 0,
        'updated_at': None if row.max_updated is None else row.max_updated.isoformat(),
        'representatives': [],
        'detector_top_class': detector_top,
        'detector_top_share': det_share,
        'detector_conf_mean': (row.conf_sum / row.conf_n) if row.conf_n else None,
        'validation_state': state,
        'review_counts': {t: row.review[t] for t in CLUSTER_REVIEW_TABS if t in row.review},
        'needs_review_count': needs_review,
        'flags': card_flags(
            size=size,
            detector_top_share=det_share,
            label_agreement=label_agreement,
            labelled_count=labelled_total,
            needs_review_count=needs_review,
            validation_state=state,
        ),
    }


# id -> (label, value of a card, descending). A card whose value is ``None``
# sorts after every card that has one; ties break on cluster_uid ascending.
_SORTS: dict[str, tuple[str, Callable[[ClusterCard], Any], bool]] = {
    'needs_review_desc': ('Needs review', lambda c: c['needs_review_count'], True),
    'size_desc': ('Largest first', lambda c: c['size'], True),
    'size_asc': ('Smallest first', lambda c: c['size'], False),
    'label_agreement_asc': ('Least label agreement', lambda c: c['label_agreement'], False),
    'detector_conf_asc': ('Lowest detector confidence', lambda c: c['detector_conf_mean'], False),
    'unvalidated_desc': ('Most unvalidated', lambda c: c['size'] - c['validated_count'], True),
    'updated_desc': ('Recently updated', lambda c: c['updated_at'], True),
    'dominant_class': (
        'Dominant class',
        lambda c: (c['dominant_class_name'] or '').casefold() or None,
        False,
    ),
}

SORT_OPTIONS: tuple[tuple[str, str], ...] = tuple((k, v[0]) for k, v in _SORTS.items())


def sort_cards(cards: list[ClusterCard], sort: str) -> list[ClusterCard]:
    _label, value, descending = _SORTS[sort]
    ordered = sorted(cards, key=lambda c: c['cluster_uid'])
    present = [c for c in ordered if value(c) is not None]
    absent = [c for c in ordered if value(c) is None]
    # reverse=True keeps equal elements in their input (cluster_uid) order.
    present.sort(key=value, reverse=descending)
    return [*present, *absent]


def _names(names: tuple[str, ...]) -> set[str]:
    return {normalize_class_name(n) for n in names}


def filter_cards(cards: list[ClusterCard], params: ClusterListParams) -> list[ClusterCard]:
    dominant = _names(params.dominant_class)
    detector = _names(params.detector_class)
    wanted_flags = set(params.flags)

    def keep(card: ClusterCard) -> bool:
        return (
            (not dominant or normalize_class_name(card['dominant_class_name'] or '') in dominant)
            and (not detector or normalize_class_name(card['detector_top_class'] or '') in detector)
            and (params.min_size is None or card['size'] >= params.min_size)
            and (params.max_size is None or card['size'] <= params.max_size)
            and (
                params.validation_state is None
                or card['validation_state'] == params.validation_state
            )
            and (not wanted_flags or bool(wanted_flags & set(card['flags'])))
            and (
                params.needs_review is None
                or (card['needs_review_count'] > 0) is params.needs_review
            )
        )

    return [c for c in cards if keep(c)]


def _representative(rep: reads.Representative, prefix: str) -> ClusterRepresentative:
    crop_id = to_wire(rep.crop_id)
    return {
        'crop_id': crop_id,
        'cluster_score': rep.score,
        'class_name': rep.class_name,
        'thumbnail_url': crop_thumbnail_url(prefix, crop_id, rep.cache_key, rep.revision),
    }


async def fetch_representatives(
    session: AsyncSession,
    part: uuid.UUID,
    cluster_uids: list[uuid.UUID],
    per_cluster: int,
) -> list[list[ClusterRepresentative]]:
    """The top ``per_cluster`` crops of each cluster, in ``cluster_uids`` order, in one statement
    (inside the caller's ``project_tx``)."""
    found = await reads.representatives(
        session, current_project_id(), part, cluster_uids, per_cluster=per_cluster
    )
    prefix = project_api_base()
    return [[_representative(r, prefix) for r in found.get(uid, [])] for uid in cluster_uids]


async def attach_display_nos(session: AsyncSession, cards: list[ClusterCard]) -> None:
    """Set each card's ``display_no`` from the serving partition; a card it does not name keeps null."""
    async with project_tx(session, current_project_id()):
        numbers = await display_numbers(session, [c['cluster_uid'] for c in cards])
    for card in cards:
        card['display_no'] = numbers.get(card['cluster_uid'])


def _response(
    cards: list[ClusterCard],
    params: ClusterListParams,
    *,
    truncated: bool,
    filling: bool,
    hidden: HiddenCounts,
) -> ClusterListResponse:
    return {
        'items': cards,
        'total': len(cards),
        'representatives_offset': params.offset,
        'representatives_limit': params.limit,
        'sort': params.sort,
        'sort_options': [{'id': i, 'label': label} for i, label in SORT_OPTIONS],
        'flag_vocabulary': list(FLAG_VOCABULARY),
        'truncated': truncated,
        'filling': filling,
        'empty_reason': None,
        'empty_message': None,
        'pending_partition': None,
        'hidden': hidden,
    }


async def _filter_where(
    session: AsyncSession, project: uuid.UUID, params: ClusterListParams
) -> FilterSql | None:
    """The item filter's SQL, ``None`` for the unfiltered read. Built before the partition is looked
    up so a malformed filter is refused whether or not a partition is served."""
    if params.cluster_uid is not None or params.item_filter.is_empty():
        return None
    scope = await resolve_scope(session, project, params.item_filter)
    return item_filter_sql(params.item_filter, scope)


async def _card_rows(
    session: AsyncSession,
    project: uuid.UUID,
    part: uuid.UUID,
    params: ClusterListParams,
    where: FilterSql | None,
) -> list[reads.CardRow]:
    if where is None:
        return await reads.card_rows(
            session, project, part, cap=params.max_clusters, only=params.cluster_uid
        )
    return await reads.filtered_card_rows(session, project, part, where, cap=params.max_clusters)


async def list_cluster_cards(
    session: AsyncSession, params: ClusterListParams
) -> ClusterListResponse:
    """The cards of the serving partition under ``params``, one transaction for the card read and the
    page's representatives.

    Raises :class:`~src.db.queries.item_filter.FilterNotMovedError` for a filter field whose family
    has not moved, and ``ValueError`` for a malformed filter."""
    project = current_project_id()
    refuse_pending(params.item_filter)
    nothing = HiddenCounts(test_holdout=0, excluded=0)
    async with project_tx(session, project):
        where = await _filter_where(session, project, params)
        serving = await reads.serving(session, project)
        if serving is None or serving.filling:
            return _response(
                [],
                params,
                truncated=False,
                filling=serving is not None,
                hidden=nothing,
            )
        rows = await _card_rows(session, project, serving.partition_id, params, where)
        # A read that came back full may have dropped smaller clusters.
        truncated = len(rows) >= params.max_clusters
        cards = sort_cards(filter_cards([row_to_card(r) for r in rows], params), params.sort)
        if params.per_cluster > 0:
            page = cards[params.offset : params.offset + params.limit]
            reps = await fetch_representatives(
                session,
                serving.partition_id,
                [uuid.UUID(c['cluster_uid']) for c in page],
                params.per_cluster,
            )
            for card, card_reps in zip(page, reps, strict=True):
                card['representatives'] = card_reps
    # The frozen holdout and ignored items are never in a card; the count says what the filter left out.
    hidden = HiddenCounts(
        **await hidden_wire(
            session, project, params.item_filter, include_test=False, include_excluded=False
        )
    )
    return _response(cards, params, truncated=truncated, filling=False, hidden=hidden)


async def representatives_page(
    session: AsyncSession, params: RepresentativesParams
) -> tuple[dict[str, list[ClusterRepresentative]], str | None]:
    """One page of the serving partition's clusters by live size, each with its representatives,
    and the cursor of the next page (``None`` on the last); empty while there is no serving
    partition or its summaries are being filled. Raises :class:`CursorError` for a foreign cursor."""
    after = (
        None
        if params.cursor is None
        else decode_cursor_state(params.cursor, reads.CLUSTER_PAGE_SORT).after
    )
    project = current_project_id()
    async with project_tx(session, project):
        serving = await reads.serving(session, project)
        if serving is None or serving.filling:
            return {}, None
        rows = await reads.cluster_page(
            session,
            serving.partition_id,
            class_id=params.class_id,
            after=after,
            limit=params.max_clusters + 1,
        )
        kept, next_cursor = split_rows(rows, reads.CLUSTER_PAGE_SORT, params.max_clusters)
        page = [row['k1'] for row in kept]
        reps = await fetch_representatives(session, serving.partition_id, page, params.per_cluster)
    return {str(uid): found for uid, found in zip(page, reps, strict=True)}, next_cursor
