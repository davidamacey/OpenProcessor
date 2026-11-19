"""The cluster list: one aggregation to cards, then server-side sort and filter.

``GET {P}/clusters`` serves every number a reviewer ranks clusters by, so the
client renders and never recomputes. The aggregation is a single request (no
per-card query); the sort and the card-level filters run over the aggregated
cards, and the response says when the aggregation was cut at ``max_clusters``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, cast

from src.config.curation_accessors import items_index
from src.config.project_context import current_project_id
from src.core.exceptions import RequestRejectedError
from src.db.session import async_session_factory, project_tx
from src.domain.cluster_flags import FLAG_VOCABULARY, ValidationState, card_flags, validation_state
from src.domain.item_filter import ItemFilter
from src.schemas.curation.views import HiddenCounts
from src.services.clustering.partitions import display_numbers
from src.services.curation import review_queries
from src.services.curation.cluster_representatives import partition_representatives_body
from src.services.curation.hidden_counts import hidden_counts
from src.services.curation.image_join import ImageJoin, join_truncated
from src.services.curation.item_filter import item_filter_clauses
from src.services.curation.wire import display_name_of
from src.services.embedding_spaces.readers import item_write_fields
from src.utils.class_names import normalize_class_name


if TYPE_CHECKING:
    from collections.abc import Callable

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.schemas.curation.clusters import (
        ClusterCard,
        ClusterListResponse,
        ClusterRepresentative,
    )
    from src.services.embedding_spaces.readers import WriteFields


CLUSTER_REVIEW_TABS: tuple[str, ...] = (
    'all',
    'detector_disagreements',
    'outliers',
    'vlm_low_conf',
    'mismatches',
)
"""Review tabs whose per-cluster member count a card serves. Each is a
``review_tab_clauses.SIMPLE_TABS`` id, so a count is the same query ``/review`` runs."""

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
    cluster_uid: str | None = None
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
    image_join: ImageJoin | None = None


def review_aggs(vector_field: str) -> dict[str, Any]:
    """One ``filters`` agg holding a filter per tab in :data:`CLUSTER_REVIEW_TABS`,
    built by the same clause builder ``GET /review/{tab}`` uses (holdout hidden,
    as there)."""
    named: dict[str, Any] = {}
    for tab in CLUSTER_REVIEW_TABS:
        must, must_not, _reason = review_queries.build_tab_query(
            tab, include_test=False, text=None, max_rank=None, vector_field=vector_field
        )
        named[tab] = {'bool': {'must': must, 'must_not': must_not}}
    return {'review': {'filters': {'filters': named}}}


def aggregation_body(params: ClusterListParams, embedding: WriteFields) -> dict[str, Any]:
    """The one search body: items grouped by their served ``cluster_uid`` with every card input."""
    base_match: dict[str, Any] = (
        {'term': {'cluster_uid': params.cluster_uid}}
        if params.cluster_uid is not None
        else {'exists': {'field': 'cluster_uid'}}
    )
    query = {
        'bool': {
            'filter': [
                base_match,
                *item_filter_clauses(
                    params.item_filter, embedding=embedding, image_join=params.image_join
                ),
            ],
            # Human-ignored items left their bucket for good; the frozen test
            # holdout is never part of a cluster the operator works.
            'must_not': [{'term': {'class_excluded': True}}, {'term': {'test_holdout': True}}],
        }
    }
    sub_aggs: dict[str, Any] = {
        'top_class': {'terms': {'field': 'class_name', 'size': 3, 'order': {'_count': 'desc'}}},
        # True labelled count: top_class only returns its top buckets, so
        # summing them undercounts clusters with many classes.
        'labelled': {'filter': {'exists': {'field': 'class_name'}}},
        'validated': {'filter': {'term': {'class_validated': True}}},
        'latest_update': {'max': {'field': 'updated_at'}},
        'detector_top': {'terms': {'field': 'detector_class_name', 'size': 1}},
        'near_dup_groups': {'cardinality': {'field': 'near_dup_group_id'}},
        'detector_conf': {'avg': {'field': 'detector_confidence'}},
        **review_aggs(embedding.vector_field),
    }
    terms = {
        'terms': {'field': 'cluster_uid', 'size': params.max_clusters, 'order': {'_count': 'desc'}},
        'aggs': sub_aggs,
    }
    return {'size': 0, 'query': query, 'aggs': {'clusters': terms}}


def bucket_to_card(bucket: dict[str, Any]) -> ClusterCard:
    """One ``cluster_uid`` bucket as a card (representatives are filled later)."""
    size = int(bucket['doc_count'])
    cls_buckets = bucket.get('top_class', {}).get('buckets', [])
    labelled_total = sum(int(b['doc_count']) for b in cls_buckets)
    if 'labelled' in bucket:
        labelled_total = max(labelled_total, int(bucket['labelled'].get('doc_count') or 0))
    top_name: str | None = None
    top_count = 0
    if cls_buckets:
        top_name = cls_buckets[0]['key']
        top_count = int(cls_buckets[0]['doc_count'])
    label_agreement = (top_count / labelled_total) if labelled_total else None
    validated_count = int(bucket.get('validated', {}).get('doc_count') or 0)
    det_buckets = bucket.get('detector_top', {}).get('buckets', [])
    detector = bucket.get('detector_top', {})
    # Members with a detector class: the top bucket plus everything the size-1 terms agg left out.
    det_total = (
        int(det_buckets[0]['doc_count']) + int(detector.get('sum_other_doc_count') or 0)
        if det_buckets
        else 0
    )
    det_share = (
        (int(det_buckets[0]['doc_count']) / det_total) if det_buckets and det_total else None
    )
    review = bucket.get('review', {}).get('buckets', {})
    review_counts = {
        tab: int(review.get(tab, {}).get('doc_count') or 0) for tab in CLUSTER_REVIEW_TABS
    }
    state: ValidationState = validation_state(size, validated_count)
    detector_top = str(det_buckets[0]['key']) if det_buckets else None
    named = display_name_of({'class_name': top_name, 'detector_class_name': detector_top}, '')
    return {
        'cluster_uid': str(bucket['key']),
        'display_no': None,
        'size': size,
        'validated_count': validated_count,
        'labelled_count': labelled_total,
        'dominant_class_name': top_name,
        'dominant_count': top_count,
        'display_name': named['display_name'],
        'display_name_kind': cast(
            'Literal["class", "detector", "none"]', named['display_name_kind']
        ),
        'near_dup_group_count': int(bucket.get('near_dup_groups', {}).get('value') or 0),
        'label_agreement': label_agreement,
        'labelled_share': (labelled_total / size) if size else None,
        'is_unlabeled': labelled_total == 0,
        'updated_at': bucket.get('latest_update', {}).get('value_as_string'),
        'representatives': [],
        'detector_top_class': detector_top,
        'detector_top_share': det_share,
        'detector_conf_mean': bucket.get('detector_conf', {}).get('value'),
        'validation_state': state,
        'review_counts': review_counts,
        'needs_review_count': review_counts['all'],
        'flags': card_flags(
            size=size,
            detector_top_share=det_share,
            label_agreement=label_agreement,
            labelled_count=labelled_total,
            needs_review_count=review_counts['all'],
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


def _representatives(hits: list[dict[str, Any]]) -> list[ClusterRepresentative]:
    reps: list[ClusterRepresentative] = []
    for h in hits:
        src = h.get('_source') or {}
        crop_id = src.get('crop_id') or h.get('_id')
        if crop_id:
            reps.append(
                {
                    'crop_id': crop_id,
                    'cluster_score': src.get('cluster_score'),
                    'class_name': src.get('class_name'),
                }
            )
    return reps


async def fetch_representatives(
    opensearch: Any, cluster_uids: list[str], per_cluster: int
) -> list[list[ClusterRepresentative]]:
    """The top ``per_cluster`` crops of each cluster, in ``cluster_uids`` order, by one msearch."""
    if not cluster_uids:
        return []
    lines: list[dict[str, Any]] = []
    for uid in cluster_uids:
        lines.append({'index': items_index()})
        lines.append(partition_representatives_body(uid, per_cluster))
    try:
        resp = await opensearch.msearch(body=lines)
    except Exception as exc:
        raise RequestRejectedError(500, f'representatives msearch failed: {exc}') from exc
    responses = resp.get('responses', [])
    return [
        _representatives(
            (((responses[i] if i < len(responses) else None) or {}).get('hits') or {}).get('hits')
            or []
        )
        for i in range(len(cluster_uids))
    ]


async def attach_display_nos(session: AsyncSession, cards: list[ClusterCard]) -> None:
    """Set each card's ``display_no`` from the serving partition; a card it does not name keeps null."""
    async with project_tx(session, current_project_id()):
        numbers = await display_numbers(session, [c['cluster_uid'] for c in cards])
    for card in cards:
        card['display_no'] = numbers.get(card['cluster_uid'])


async def attach_item_display_nos(items: list[dict[str, Any]]) -> None:
    """Set ``display_no`` on each served item's nested cluster with one lookup for the page."""
    refs = [i['cluster'] for i in items if i.get('cluster') and i['cluster'].get('uid')]
    if not refs:
        return
    # Own session, opened only when a page has clustered items: the list routes stay free of
    # the database otherwise.
    async with async_session_factory()() as session, project_tx(session, current_project_id()):
        numbers = await display_numbers(session, sorted({r['uid'] for r in refs}))
    for ref in refs:
        ref['display_no'] = numbers.get(ref['uid'])


async def _hidden(opensearch: Any, params: ClusterListParams) -> HiddenCounts:
    """What the filter leaves out: cards never count the frozen holdout or ignored items."""
    clauses = item_filter_clauses(
        params.item_filter, embedding=await item_write_fields(), image_join=params.image_join
    )
    return HiddenCounts(
        **await hidden_counts(opensearch, clauses, include_test=False, include_excluded=False)
    )


async def list_cluster_cards(opensearch: Any, params: ClusterListParams) -> ClusterListResponse:
    body = aggregation_body(params, await item_write_fields())
    try:
        hidden = await _hidden(opensearch, params)
        resp = await opensearch.search(index=items_index(), body=body)
    except Exception as exc:
        raise RequestRejectedError(500, f'clusters query failed: {exc}') from exc
    buckets = resp.get('aggregations', {}).get('clusters', {}).get('buckets', [])
    # An aggregation that came back full may have dropped smaller clusters.
    truncated = len(buckets) >= params.max_clusters
    cards = sort_cards(filter_cards([bucket_to_card(b) for b in buckets], params), params.sort)
    if params.per_cluster > 0:
        page = cards[params.offset : params.offset + params.limit]
        reps = await fetch_representatives(
            opensearch, [c['cluster_uid'] for c in page], params.per_cluster
        )
        for card, card_reps in zip(page, reps, strict=True):
            card['representatives'] = card_reps
    return {
        'items': cards,
        'total': len(cards),
        'representatives_offset': params.offset,
        'representatives_limit': params.limit,
        'sort': params.sort,
        'sort_options': [{'id': i, 'label': label} for i, label in SORT_OPTIONS],
        'flag_vocabulary': list(FLAG_VOCABULARY),
        'truncated': truncated,
        'join_truncated': join_truncated(params.image_join),
        'empty_reason': None,
        'empty_message': None,
        'pending_partition': None,
        'hidden': hidden,
    }
