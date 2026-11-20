"""``GET /stats/dataset``: the dashboard payload built from the record's summaries.

``build_dataset_stats`` reads the grouped rows of :mod:`src.db.repos.stats_reads` (exact from the
``_now`` views, or grouped over the filtered items) and rolls them up into the fixed wire fields
Cropwright reads plus the pipeline dashboard fields. The Triton repository listing (for the region
stall reason) is injected by the caller.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.config.region_source import CANDIDATE_IMPORT
from src.config.region_state import RegionStatus
from src.db.queries.item_filter import item_filter_sql
from src.db.repos import embedding_spaces, stats_reads, vector_state_counts
from src.db.repos.item_reads import resolve_scope
from src.db.session import project_tx
from src.domain.embedding_spaces import Target
from src.domain.ingest_class_sources import (
    CLASSIFIER_VLM_AGREEMENT_CLASS_SOURCE,
    CLUSTER_MAJORITY_CLASS_SOURCE,
    DEFAULT_PROPOSAL_CLASS_SOURCE,
    DETECTOR_CLASS_SOURCE,
    LABEL_IMPORT_CLASS_SOURCE,
    VLM_CLASS_SOURCE,
    classifier_class_sources,
    unlabeled_proposal_class_sources,
)
from src.domain.tallies import NO_CLASS
from src.services.curation import stats_imports as imp
from src.services.curation.region_dependency_health import check_region_dependencies, stall_reason
from src.services.curation.stats_embedding import EmbeddingBreakdown, EmbeddingByState
from src.services.detection.profile_registry import region_profile_or_neutral
from src.utils.timeutil import now_iso


if TYPE_CHECKING:
    import uuid
    from collections.abc import Awaitable, Callable

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter import FilterSql
    from src.db.repos.stats_reads import BoxRow, ItemRow, RegionRow
    from src.domain.item_filter import ItemFilter


_HUMAN_SOURCE_PREFIXES = ('human',)
# The region state of an item the region stage has not seen reads as the sentinel text.
_NO_STATUS = ''


def sum_prefixed(buckets: dict[str, int], prefix: str) -> int:
    """Sum bucket counts whose key starts with ``prefix``. An empty prefix
    (e.g. no detector configured) matches nothing rather than everything."""
    if not prefix:
        return 0
    return sum(cnt for k, cnt in buckets.items() if k.startswith(prefix))


def _by(rows: Any, key: str) -> dict[str, int]:
    """Counts summed per value of ``key`` (a column of the row tuple)."""
    out: dict[str, int] = {}
    for r in rows:
        out[getattr(r, key)] = out.get(getattr(r, key), 0) + r.n
    return out


def rollup_class_sources(by_source: dict[str, int]) -> dict[str, int]:
    """Roll up the ``class_source`` counts of items that carry a class into the dashboard taxonomy.

    ``by_human`` counts ONLY a human-prefixed source ('human', 'human_move'): an auto-validator
    also sets ``class_validated`` but that is not a human label. Class-less items never come here
    (a detector proposal is counted under ``unlabeled.by_proposal``).
    """
    classifier_sources = classifier_class_sources() | {
        CLUSTER_MAJORITY_CLASS_SOURCE,
        CLASSIFIER_VLM_AGREEMENT_CLASS_SOURCE,
    }
    out = {
        'by_human': 0,
        'by_vlm': 0,
        'by_classifier': 0,
        'by_detector': 0,
        'by_import': 0,
        'other': 0,
    }
    for key, cnt in by_source.items():
        if key == LABEL_IMPORT_CLASS_SOURCE:
            out['by_import'] += cnt
        elif key.startswith(_HUMAN_SOURCE_PREFIXES):
            out['by_human'] += cnt
        elif key.startswith(VLM_CLASS_SOURCE):
            out['by_vlm'] += cnt
        elif key == DETECTOR_CLASS_SOURCE:
            out['by_detector'] += cnt
        elif key in classifier_sources:
            out['by_classifier'] += cnt
        else:
            out['other'] += cnt
    return out


_LABELED_ROW_LABELS = (
    ('by_human', 'Human'),
    ('by_import', 'Imported'),
    ('by_vlm', 'VLM suggestions'),
    ('by_classifier', 'Classifier'),
    ('by_detector', 'Detector, unchecked'),
    ('other', 'Other'),
)


def _share(count: int, whole: int) -> float:
    return round(count / whole, 4) if whole else 0.0


def labeled_block(rollup: dict[str, int]) -> dict[str, Any]:
    """The ``labeled`` wire block: the provenance counts plus the served ``total`` and one
    ``rows`` entry per provenance (label, count, share of ``total``), so no client sums."""
    total = sum(rollup[key] for key, _ in _LABELED_ROW_LABELS)
    return {
        **rollup,
        'total': total,
        'rows': [
            {'key': key, 'label': label, 'count': rollup[key], 'share': _share(rollup[key], total)}
            for key, label in _LABELED_ROW_LABELS
        ],
    }


def count_by_proposal(no_class: dict[str, int]) -> int:
    """Class-less items whose source is a detector's "proposed but not yet classified" marker
    (``unlabeled_proposal_class_sources()`` plus the ingest-model default)."""
    proposal_sources = unlabeled_proposal_class_sources() | {DEFAULT_PROPOSAL_CLASS_SOURCE}
    return sum(n for k, n in no_class.items() if k in proposal_sources)


async def read_last_clustering_meta(
    session: AsyncSession,
    fallback_residual: int,
    fallback_noise: int,
) -> dict[str, Any]:
    """The last finished item clustering run, from the newest ``ready`` or ``discarded``
    partition (whichever path started the run). ``cluster_count`` is the run's own count (the
    caller serves it as the current count and as ``last_run_cluster_count``). With no partition
    the time and method are ``None`` and the counts fall back to ``fallback_*``."""
    from src.config.project_context import current_project_id
    from src.db.session import project_tx
    from src.services.clustering.partitions import list_partitions

    async with project_tx(session, current_project_id()):
        rows = await list_partitions(session, target='item', limit=20)
    finished = next((r for r in rows if r.status in ('ready', 'discarded')), None)
    if finished is None:
        return {
            'last_run_at': None,
            'cluster_count': 0,
            'residual_count': fallback_residual,
            'noise_count': fallback_noise,
            'method': None,
        }
    return {
        'last_run_at': finished.created_at,
        'cluster_count': int(finished.n_clusters or 0),
        'residual_count': int(finished.n_items or fallback_residual),
        'noise_count': int(finished.n_unassigned or fallback_noise),
        'method': finished.method,
    }


async def _embedding_block(
    session: AsyncSession, project_id: uuid.UUID, where: FilterSql | None
) -> dict[str, Any] | None:
    """Items per embedding state in the primary item space; ``None`` when the project has no
    primary item space (unknown, never zero)."""
    space = await embedding_spaces.get_primary_space(session, project_id, Target.ITEM)
    if space is None:
        return None
    n = await vector_state_counts.count_by_state(
        session, project_id, table=space.vector_table, space_id=space.id, where=where
    )
    return EmbeddingBreakdown(
        embedded=n.embedded,
        not_embedded=n.not_selected + n.deferred + n.failed,
        by_state=EmbeddingByState(
            embedded=n.embedded, not_selected=n.not_selected, deferred=n.deferred, failed=n.failed
        ),
    ).model_dump()


async def _read(
    session: AsyncSession, project_id: uuid.UUID, item_filter: ItemFilter
) -> tuple[list[ItemRow], list[RegionRow], list[BoxRow], dict[str, Any] | None]:
    """The summary rows and the embedding block of the items the filter selects, in one transaction."""
    async with project_tx(session, project_id):
        if item_filter.is_empty():
            where = None
            items, regions, boxes = await stats_reads.unfiltered_rows(session, project_id)
        else:
            scope = await resolve_scope(session, project_id, item_filter)
            where = item_filter_sql(item_filter, scope)
            items, regions, boxes = await stats_reads.filtered_rows(session, project_id, where)
        return items, regions, boxes, await _embedding_block(session, project_id, where)


async def build_dataset_stats(
    item_filter: ItemFilter,
    session: AsyncSession,
    *,
    repository_index: Callable[[], Awaitable[list[dict[str, Any]]]],
) -> dict[str, Any]:
    """Overall dataset balance + label-source + pipeline breakdown.

    ``total_crops``, ``validated``, ``test_holdout`` and ``by_source`` are fixed wire fields that
    Cropwright reads. Counts come from the summaries, so with no filter they are exact; a region
    count is of region boxes. ``embedding`` counts the items per state in the primary item space
    (``None`` for a project without one: unknown, never a zero).

    Raises ``ValueError`` for a filter that cannot be built and
    :class:`~src.db.queries.item_filter.FilterNotMovedError` for one of a family not moved.
    """
    from src.config.project_context import current_project_id

    project_id = current_project_id()
    items, regions, boxes, embedding = await _read(session, project_id, item_filter)

    total = sum(r.n for r in items)
    with_class = [r for r in items if r.class_id != NO_CLASS]
    no_class = [r for r in items if r.class_id == NO_CLASS]
    rollup = rollup_class_sources(_by(with_class, 'class_source'))
    no_class_sources = _by(no_class, 'class_source')
    vlm_no_class = sum_prefixed(no_class_sources, VLM_CLASS_SOURCE)
    by_proposal = count_by_proposal(no_class_sources)
    validated = sum(r.n for r in items if r.class_validated)
    validated_by_import = sum(
        r.n for r in items if r.class_validated and r.class_source == LABEL_IMPORT_CLASS_SOURCE
    )

    profile = region_profile_or_neutral()
    detector_boxes = _by(boxes, 'detector')
    regions_by_detector = sum_prefixed(detector_boxes, profile.detector_model)
    regions_by_segmenter = sum_prefixed(detector_boxes, profile.segmenter_name)
    regions_by_human_drew = sum_prefixed(detector_boxes, profile.human_detector_name)
    boxed = sum(b.n for b in boxes if b.state in ('accepted', RegionStatus.FALSE_POSITIVE.value))

    verifier_counts = {k: n for k, n in _by(regions, 'region_verifier').items() if k}
    verified_by_human = sum_prefixed(verifier_counts, profile.human_detector_name)
    verified_by_vlm = imp.verified_by_vlm(verifier_counts, verified_by_human)
    human = profile.human_detector_name
    validated_by_human = sum(
        r.n for r in regions if r.region_validated and r.region_verifier in ('human', human)
    )
    validated_by_import_regions = sum(
        r.n for r in regions if r.region_validated and r.region_verifier == imp.IMPORT_VERIFIER
    )

    status_counts = _by(regions, 'region_status')
    pending_detection = status_counts.get(RegionStatus.PENDING_DETECTION, 0)
    pending_verification = status_counts.get(RegionStatus.PENDING_VERIFICATION, 0)
    region_deps = await check_region_dependencies(session, repository_index, profile)
    region_stall_reason = stall_reason(region_deps, pending_detection=pending_detection)

    cluster_meta = await read_last_clustering_meta(session, fallback_residual=0, fallback_noise=0)
    cluster_meta['last_run_cluster_count'] = cluster_meta['cluster_count'] or None

    return {
        'as_of': now_iso(),
        'total_crops': total,
        'validated': validated,
        'validated_by_import': validated_by_import,
        'test_holdout': sum(r.n for r in items if r.holdout),
        'by_source': [{'key': k, 'doc_count': n} for k, n in sorted(_by(items, 'source').items())],
        'labeled': labeled_block(rollup),
        'regions': {
            'boxed': boxed,
            'coverage_share': _share(boxed, total),
            'confirmed': status_counts.get(RegionStatus.DETECTED, 0),
            'total_detected': sum(detector_boxes.values()),
            'by_detector': regions_by_detector,
            'by_segmenter': regions_by_segmenter,
            'by_human_drew': regions_by_human_drew,
            'verified_by_human': verified_by_human,
            'verified_by_vlm': verified_by_vlm,
            'validated_by_human': validated_by_human,
            'by_import': detector_boxes.get(CANDIDATE_IMPORT, 0),
            'verified_by_import': verifier_counts.get(imp.IMPORT_VERIFIER, 0),
            'validated_by_import': validated_by_import_regions,
        },
        'unlabeled': {
            'pending_detection': pending_detection,
            'pending_verification': pending_verification,
            'no_label_source': sum(r.n for r in no_class),
            'vlm_no_class': vlm_no_class,
            'by_proposal': by_proposal,
        },
        'in_progress': {
            'region_drain_total_unfinished': pending_detection + pending_verification,
            'region_stall_reason': region_stall_reason,
        },
        'clusters': cluster_meta,
        'embedding': embedding,
    }
