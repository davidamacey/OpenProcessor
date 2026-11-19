"""Query helpers for ``GET /crops``: the ``sort`` whitelist and the
confidence band. Kept out of the router so it stays a thin HTTP layer."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.domain.embedding_state import embedded_clause


if TYPE_CHECKING:
    from src.schemas.curation.views import SortOption


# Sortable item fields -> the ``unmapped_type`` OpenSearch needs when a
# shard has no document carrying the field yet.
CROP_SORT_FIELDS: dict[str, str] = {
    'updated_at': 'date',
    'created_at': 'date',
    'confidence': 'float',
    'detector_confidence': 'float',
    'crop_rank_in_image': 'integer',
    'crop_area_norm': 'float',
    'blur_lap_ratio': 'float',
    'cluster_score': 'float',
    'mistakenness_score': 'float',
    'uniqueness_score': 'float',
    'class_name': 'keyword',
    'detector_class_name': 'keyword',
    'validated': 'boolean',
}

# A sort id that names a stored field under another name.
_STORED_FIELD = {'validated': 'class_validated'}

# What each direction of each sort id means, as the user reads it.
CROP_SORT_LABELS: dict[str, dict[str, str]] = {
    'updated_at': {'asc': 'Least recently updated', 'desc': 'Recently updated'},
    'created_at': {'asc': 'Oldest first', 'desc': 'Newest first'},
    'confidence': {'asc': 'Confidence (low first)', 'desc': 'Confidence (high first)'},
    'detector_confidence': {
        'asc': 'Detector confidence (low first)',
        'desc': 'Detector confidence (high first)',
    },
    'crop_rank_in_image': {
        'asc': 'Largest in its image first',
        'desc': 'Smallest in its image first',
    },
    'crop_area_norm': {'asc': 'Smallest box first', 'desc': 'Largest box first'},
    'blur_lap_ratio': {'asc': 'Blurriest first', 'desc': 'Sharpest first'},
    'cluster_score': {'asc': 'Cluster fit (worst first)', 'desc': 'Cluster fit (best first)'},
    'mistakenness_score': {
        'asc': 'Mistakenness (low first)',
        'desc': 'Mistakenness (high first)',
    },
    'uniqueness_score': {'asc': 'Uniqueness (low first)', 'desc': 'Uniqueness (high first)'},
    'class_name': {'asc': 'Class (A to Z)', 'desc': 'Class (Z to A)'},
    'detector_class_name': {'asc': 'Detector class (A to Z)', 'desc': 'Detector class (Z to A)'},
    'validated': {'asc': 'Not validated first', 'desc': 'Validated first'},
}

DEFAULT_CROP_SORT = 'updated_at:desc'

CROP_SORT_OPTIONS: list[SortOption] = [
    {'id': f'{field}:{direction}', 'label': label}
    for field, labels in CROP_SORT_LABELS.items()
    for direction, label in labels.items()
]


def parse_crop_sort(sort: str | None) -> tuple[str, list[dict[str, Any]]]:
    """``'<field>[:asc|desc]'`` -> the canonical sort id and its OpenSearch sort clause.

    Raises ``ValueError`` (the router maps it to 400) for an unknown field
    or direction, listing the valid choices. Missing values sort last in
    either direction. The clause has no tiebreak: the paging helper appends ``crop_id``.
    """
    spec = (sort or DEFAULT_CROP_SORT).strip()
    field, _, direction = spec.partition(':')
    field = field.strip()
    direction = (direction.strip() or 'desc').lower()
    if field not in CROP_SORT_FIELDS:
        msg = f'unknown sort field {field!r}; choose from {sorted(CROP_SORT_FIELDS)}'
        raise ValueError(msg)
    if direction not in ('asc', 'desc'):
        msg = f"unknown sort direction {direction!r}; use 'asc' or 'desc'"
        raise ValueError(msg)
    clause = {
        _STORED_FIELD.get(field, field): {
            'order': direction,
            'missing': '_last',
            'unmapped_type': CROP_SORT_FIELDS[field],
        }
    }
    return f'{field}:{direction}', [clause]


def confidence_band(conf_min: float | None, conf_max: float | None) -> dict[str, Any] | None:
    """Inclusive ``confidence`` range clause, or None when neither bound is set."""
    if conf_min is None and conf_max is None:
        return None
    if conf_min is not None and conf_max is not None and conf_min > conf_max:
        msg = f'conf_min ({conf_min}) is greater than conf_max ({conf_max})'
        raise ValueError(msg)
    rng: dict[str, float] = {}
    if conf_min is not None:
        rng['gte'] = conf_min
    if conf_max is not None:
        rng['lte'] = conf_max
    return {'range': {'confidence': rng}}


def classifier_low_confidence_clause(lt: float) -> dict[str, Any]:
    """``classifier_conf_lt`` filter: ``classifier_raw_confidence``
    is never written in production (only a seed/test harness writes it), so a
    filter keyed on it was a permanent no-op. Points at the stored
    ``confidence`` field instead, restricted to items a classifier actually
    scored -- OR no classifier prediction at all (COCO/VLM-only blind spots),
    not silently dropped by a plain range clause.
    """
    from src.domain.ingest_class_sources import (
        classifier_class_sources,
        unlabeled_proposal_class_sources,
    )

    return {
        'bool': {
            'should': [
                {
                    'bool': {
                        'filter': [
                            {'terms': {'class_source': sorted(classifier_class_sources())}},
                            {'range': {'confidence': {'lt': lt}}},
                        ]
                    }
                },
                {'terms': {'class_source': sorted(unlabeled_proposal_class_sources())}},
            ],
            'minimum_should_match': 1,
        }
    }


EMPTY_MESSAGES: dict[str, str] = {
    'no_items': 'No detections yet. Ingest images to create some.',
    'no_match': 'No detections match this filter.',
}


def empty_state(total: int, *, narrowed: bool) -> tuple[str | None, str | None]:
    """``(empty_reason, empty_message)`` for a list that matched ``total`` items."""
    if total:
        return None, None
    reason = 'no_match' if narrowed else 'no_items'
    return reason, EMPTY_MESSAGES[reason]


def crops_page(
    *,
    total: int,
    next_cursor: str | None,
    limit: int,
    crops: list[dict[str, Any]],
    sort_applied: str,
    narrowed: bool = False,
    method: str | None = None,
    version: str | None = None,
    n_pool: int | None = None,
    n_unembedded: int | None = None,
    suggested_reprocess: dict[str, Any] | None = None,
    hidden: dict[str, Any] | None = None,
    total_capped: bool = False,
    total_unknown: bool = False,
) -> dict[str, Any]:
    """``CropsPageResponse``-shaped envelope around serialized items."""
    reason, message = empty_state(total, narrowed=narrowed)
    return {
        'total': total,
        'total_capped': total_capped,
        'total_unknown': total_unknown,
        'next_cursor': next_cursor,
        'limit': limit,
        'crops': crops,
        'sort_applied': sort_applied,
        'sort_options': CROP_SORT_OPTIONS,
        'empty_reason': reason,
        'empty_message': message,
        'method': method,
        'version': version,
        'n_pool': n_pool,
        'n_unembedded': n_unembedded,
        'suggested_reprocess': suggested_reprocess,
        'hidden': hidden,
    }


def with_exists_filter(query_clause: dict[str, Any], field: str) -> dict[str, Any]:
    """AND an ``exists`` filter onto ``query_clause`` — docs without
    the ranking field can't be scored, so excluding them up front keeps
    the outliers/diverse pool query and its exact count in sync with
    what the ranker actually fetches."""
    exists_clause = embedded_clause(field)
    if 'bool' in query_clause:
        merged = dict(query_clause['bool'])
        merged['filter'] = [*(merged.get('filter') or []), exists_clause]
        return {'bool': merged}
    return {'bool': {'filter': [query_clause, exists_clause]}}


async def embedding_pool_query_and_count(
    opensearch: Any, index: str, query_clause: dict[str, Any], field: str
) -> tuple[dict[str, Any], int]:
    """Narrow ``query_clause`` to docs with ``field`` + its exact count."""
    pool_query = with_exists_filter(query_clause, field)
    resp = await opensearch.count(index=index, body={'query': pool_query})
    return pool_query, int((resp or {}).get('count', 0))


__all__ = [
    'CROP_SORT_FIELDS',
    'CROP_SORT_LABELS',
    'CROP_SORT_OPTIONS',
    'DEFAULT_CROP_SORT',
    'confidence_band',
    'crops_page',
    'embedding_pool_query_and_count',
    'parse_crop_sort',
    'with_exists_filter',
]
